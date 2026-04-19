import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as npx
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw, ImageFont
import math

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
print(f"Executing on: {device}")

# =========
# LAYERS
# =========

class BioLinear(nn.Module):
    def __init__(self, in_features, out_features, lr, trace_decay=0.9):
        super().__init__()
        self.lr = lr
        self.trace_decay = trace_decay
        temp_weight = torch.empty(out_features, in_features)
        torch.nn.init.orthogonal_(temp_weight)
        self.weight = nn.Parameter(temp_weight.to(device))
        self.weight.requires_grad = False
        self.trace = torch.zeros_like(self.weight, device=device)
        self.consolidated_weight = self.weight.clone()

    def forward(self, x, td_pred=None):
        activation = F.relu(F.linear(x, self.weight))
        error = torch.zeros_like(activation)
        if td_pred is not None:
            error = activation - td_pred
            activation = torch.clamp(activation - 0.1 * error, min=0.0)
        if self.training:
            co_act = torch.matmul(activation.T, x) / x.shape[0]
            self.trace = self.trace_decay * self.trace + co_act
            y_sq = torch.mean(activation ** 2, dim=0).view(-1, 1)
            oja_penalty = y_sq * self.weight
            self.weight.data += self.lr * (self.trace - oja_penalty)
            self.weight.data = F.normalize(self.weight.data, p=2, dim=1)
        return activation, error

    def consolidate(self, alpha=0.05):
        self.consolidated_weight.data = (
            (1 - alpha) * self.consolidated_weight.data + alpha * self.weight.data
        )
        self.weight.data = self.consolidated_weight.data.clone()

class V5(nn.Module):
    def __init__(self, in_features, out_features, lr=1e-5):
        super().__init__()
        self.lr = lr
        temp_weight = torch.empty(out_features, in_features)
        torch.nn.init.orthogonal_(temp_weight)
        self.weight = nn.Parameter(temp_weight.to(device))
        self.weight.requires_grad = False
        self.prev_state = None

    def forward(self, x):
        if self.prev_state is None:
            self.prev_state = x.detach()
            return torch.zeros((x.shape[0], self.weight.shape[0]), device=x.device)
        motion_signal = F.relu(x - self.prev_state)
        v5_activation = F.relu(F.linear(motion_signal, self.weight))
        self.prev_state = x.detach()
        if self.training:
            update = torch.matmul(v5_activation.T, motion_signal) / x.shape[0]
            self.weight.data += self.lr * update
        return v5_activation

class BioConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, lr, trace_decay=0.95, is_plastic=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.lr = lr
        self.trace_decay = trace_decay
        self.is_plastic = is_plastic
        w_shape = (out_channels, in_channels, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.empty(w_shape, device=device))
        torch.nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        self.weight.data *= 3.0
        self.weight.requires_grad = False
        self.trace = torch.zeros_like(self.weight, device=device)

    def forward(self, x, td_pred=None):
        activation = F.relu(F.conv2d(x, self.weight, stride=self.stride))
        error = torch.zeros_like(activation)
        if td_pred is not None:
            error = activation - td_pred
            activation = activation - 0.1 * error
        if self.is_plastic and self.training:
            B, C_in, H, W = x.shape
            patches = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride)
            B, C_out, H_out, W_out = activation.shape
            act_flat = activation.view(B, C_out, -1)
            co_act_flat = (
                torch.bmm(act_flat, patches.transpose(1, 2)).mean(dim=0)
                / (activation.shape[2] * activation.shape[3])
            )
            co_act = co_act_flat.view_as(self.weight)
            self.trace = self.trace_decay * self.trace + co_act
            y_sq = act_flat.pow(2).mean(dim=(0, 2)).view(C_out, 1, 1, 1)
            oja_penalty = y_sq * self.weight
            self.weight.data += self.lr * (self.trace - oja_penalty)
        return activation, error

class AcetylcholineGate(nn.Module):
    def __init__(self, num_channels, decay=0.97, temporal_weight=0.6, contrast_weight=0.4, threshold=0.04):
        super().__init__()
        self.decay = decay
        self.temporal_weight = temporal_weight
        self.contrast_weight = contrast_weight
        self.threshold = threshold
        self.num_channels = num_channels
        self.register_buffer('running_mean', None)
        cs = torch.tensor([
            [ 0., -1.,  0.],
            [-1.,  4., -1.],
            [ 0., -1.,  0.]
        ], dtype=torch.float32)
        self.register_buffer('cs_kernel', cs.view(1, 1, 3, 3))

    def forward(self, v2: torch.Tensor):
        B, C, H, W = v2.shape
        if self.running_mean is None:
            self.running_mean = v2.detach().mean(dim=0, keepdim=True)
            
        temporal_diff = (v2 - self.running_mean).abs()
        temporal_novelty = temporal_diff.mean(dim=1, keepdim=True)

        max_temp = temporal_novelty.amax(dim=(2, 3), keepdim=True)
        temporal_novelty = temporal_novelty / torch.clamp(max_temp, min=0.2)
        
        if self.training:
            self.running_mean = (
                self.decay * self.running_mean
                + (1.0 - self.decay) * v2.detach().mean(dim=0, keepdim=True)
            )
            
        cs_kernel_dw = self.cs_kernel.expand(C, 1, 3, 3)
        contrast_map = F.conv2d(v2, cs_kernel_dw, padding=1, groups=C).abs()
        contrast_spatial = contrast_map.mean(dim=1, keepdim=True)

        max_cont = contrast_spatial.amax(dim=(2, 3), keepdim=True)
        contrast_spatial = contrast_spatial / torch.clamp(max_cont, min=0.2)
        
        ach_map = (self.temporal_weight * temporal_novelty + self.contrast_weight * contrast_spatial)
        ach_gate = F.avg_pool2d(
            (ach_map > self.threshold).float() * ach_map,
            kernel_size=3, stride=1, padding=1
        )
        gated_v2 = v2 * ach_gate
        return gated_v2, ach_gate

class Fovea(nn.Module):
    def __init__(self, fovea_px=32, retina_size=256, v2_size=62, threshold=0.15):
        super().__init__()
        self.fovea_px = fovea_px
        self.retina_size = retina_size
        self.v2_size = v2_size
        self.pad = fovea_px // 2
        self.scale = retina_size / v2_size
        self.threshold = threshold
        
        self.nms_pool = nn.MaxPool2d(kernel_size=9, stride=1, padding=4)

    def forward(self, retina: torch.Tensor, ach_map: torch.Tensor):
        B = retina.shape[0]
        padded = F.pad(retina, (self.pad, self.pad, self.pad, self.pad))
        
        crops = []
        cy_list, cx_list = [], []
        batch_indices = []

        for b in range(B):
            ach_b = ach_map[b:b+1]
            
            local_max = self.nms_pool(ach_b)
            peaks = (ach_b == local_max) & (ach_b > self.threshold)
            peak_coords = peaks.nonzero(as_tuple=False)

            if len(peak_coords) > 0:
                peak_vals = ach_b[peak_coords[:, 0], peak_coords[:, 1], peak_coords[:, 2], peak_coords[:, 3]]
                sorted_indices = torch.argsort(peak_vals, descending=True)

                peak_coords = peak_coords[sorted_indices][:3]
            else:

                max_idx = torch.argmax(ach_b.view(-1))
                peak_coords = torch.tensor([[0, 0, max_idx // self.v2_size, max_idx % self.v2_size]], device=ach_map.device)

            for peak in peak_coords:
                cy_v2, cx_v2 = peak[2], peak[3]
                cy_px = (cy_v2.float() * self.scale).long().clamp(self.pad, self.retina_size - self.pad - 1)
                cx_px = (cx_v2.float() * self.scale).long().clamp(self.pad, self.retina_size - self.pad - 1)
                
                y, x = cy_px.item(), cx_px.item()
                crop = padded[b:b+1, :, y : y + self.fovea_px, x : x + self.fovea_px]
                
                crops.append(crop)
                cy_list.append(cy_px)
                cx_list.append(cx_px)
                batch_indices.append(b)
                
        return torch.cat(crops, dim=0), (torch.stack(cy_list), torch.stack(cx_list)), batch_indices

# ==================================================
# Inferotemporal Cortex (Adaptive Resonance Theory)
# ==================================================

class InferotemporalCortex(nn.Module):
    """
    IT using Adaptive Resonance Theory
    """
    def __init__(self, visual_dim, max_symbols=50, lr_memory=1e-2, action_dim=26,
                 vigilance=0.85, v5_threshold=0.015, divisive_beta=0.10):
        super().__init__()
        self.visual_dim = visual_dim
        self.max_symbols = max_symbols
        self.lr_memory = lr_memory
        self.action_dim = action_dim
        
        self.vigilance = vigilance
        self.v5_threshold = v5_threshold
        self.divisive_beta = divisive_beta
        self.active_threshold = 0.05
        self.num_recruited = 0


        self.register_buffer('symbol_memory', torch.zeros(max_symbols, visual_dim, device=device))
        self.register_buffer('motor_binding', torch.zeros(max_symbols, action_dim, device=device))
        self.register_buffer('symbol_counts', torch.zeros(max_symbols, device=device))
        self.register_buffer('symbol_location', torch.full((max_symbols, 2), -1000.0, device=device))
        self.spatial_sigma = 30.0

    def _divisive_normalization(self, x: torch.Tensor, alpha=0.05, beta=0.6, gamma=2.0) -> torch.Tensor:
        if x.shape[1] == 0:
            return x

        E = F.relu(x) ** gamma

        inhibition = beta * E.sum(dim=1, keepdim=True)
        
        return E / (alpha + inhibition)
        
    def force_recruit(self) -> int:
        if self.num_recruited >= self.max_symbols:
            return self.num_recruited - 1
        sid = self.num_recruited
        self.num_recruited += 1
        print(f"\n🗺️  [PARIETAL RECRUITMENT] Forcing Symbol {sid} for new spatial location")
        return sid

    def forward(self, visual_features: torch.Tensor, v5_motion_energy: float, action_vector=None, forced_symbol_ids=None):
        B = visual_features.shape[0]
        

        feat_centered = visual_features - visual_features.mean(dim=1, keepdim=True)
        norm_feat = F.normalize(feat_centered, p=2, dim=1) # [B, 256]

        if forced_symbol_ids is None and self.training and v5_motion_energy > self.v5_threshold:
            for b in range(B):
                is_novel = True
                feature_energy = visual_features[b].abs().sum().item()
                if self.num_recruited > 0:
                    sims = torch.matmul(norm_feat[b:b+1], self.symbol_memory[:self.num_recruited].T)
                    max_sim = sims.max().item()
                    if feature_energy > 5.0:
                        print(f"  [IT Eval] Crop {b} | Max Sim: {max_sim:.3f} | Energy: {feature_energy:.1f}")
                    if max_sim >= self.vigilance:
                        is_novel = False
                if is_novel and self.num_recruited < self.max_symbols and feature_energy > 5.0:
                    sid = self.num_recruited
                    self.symbol_memory[sid] = norm_feat[b].detach()
                    self.symbol_counts[sid] += 1
                    self.num_recruited += 1
                    print(f"\n [NEURON RECRUITMENT] Spawning Symbol {sid} (Energy: {feature_energy:.1f})")

        if self.num_recruited == 0:
            return (torch.zeros(B, dtype=torch.long, device=device),
                    torch.zeros(B, device=device),
                    torch.zeros(B, 0, device=device))

        active_memory = self.symbol_memory[:self.num_recruited]
        raw_sim = torch.matmul(norm_feat, active_memory.T)  # [B, num_recruited]
        pop_act = self._divisive_normalization(raw_sim)

        if forced_symbol_ids is not None:
            forced = torch.tensor(forced_symbol_ids, dtype=torch.long, device=device)

            forced = forced.clamp(0, self.num_recruited - 1)
            winner_ids = forced
            winner_scores = torch.ones(B, device=device)
        else:
            winner_scores, winner_ids = torch.max(pop_act, dim=1)

        if self.training:
            for b in range(B):
                if forced_symbol_ids is not None:
                    sid = winner_ids[b].item()
                    delta = norm_feat[b] - self.symbol_memory[sid]
                    self.symbol_memory[sid] += self.lr_memory * delta
                    self.symbol_memory[sid] = F.normalize(self.symbol_memory[sid], p=2, dim=0)
                    self.symbol_counts[sid] += 1
                else:
                    active_mask = pop_act[b] > self.active_threshold
                    for sid in active_mask.nonzero(as_tuple=False).view(-1).tolist():
                        w = pop_act[b, sid].item()
                        delta = norm_feat[b] - self.symbol_memory[sid]
                        self.symbol_memory[sid] += self.lr_memory * w * delta
                        self.symbol_memory[sid] = F.normalize(self.symbol_memory[sid], p=2, dim=0)
                        self.symbol_counts[sid] += 1

            if action_vector is not None:
                for b in range(B):
                    wid = winner_ids[b].item()
                    self.motor_binding[wid] += action_vector[0].detach()

        return winner_ids, winner_scores, pop_act

    def get_binding_report(self):
        report = {}
        for sym_id in range(self.num_recruited):
            total = self.motor_binding[sym_id].sum().item()
            if total < 1.0: continue
            best_action = self.motor_binding[sym_id].argmax().item()
            confidence  = self.motor_binding[sym_id][best_action].item() / (total + 1e-6)
            report[sym_id] = {
                'best_action': chr(ord('A') + best_action),
                'confidence': confidence,
                'total_events': int(total),
                'count': int(self.symbol_counts[sym_id].item()),
            }
        return report
        
class ParietalCortex(nn.Module):
    def __init__(self, canvas_size=256, max_trackers=20, spatial_threshold=25.0):
        super().__init__()
        self.canvas_size = canvas_size
        self.max_trackers = max_trackers
        self.spatial_threshold = spatial_threshold 
        
        self.register_buffer('priority_map', torch.zeros(1, 1, canvas_size, canvas_size, device=device))

        self.register_buffer('trackers', torch.zeros(max_trackers, 4, device=device))
        self.num_active_trackers = 0
        
    def assign_symbol_ids(self, fovea_coords, it_module) -> list:
        """
        Messaging to IT from Parietal Cortex
        """
        cy_px_list, cx_px_list = fovea_coords
        N = len(cy_px_list)
        assigned_ids = []

        for n in range(N):
            y = cy_px_list[n].item()
            x = cx_px_list[n].item()

            matched_tracker_idx = -1
            if self.num_active_trackers > 0:
                active_locs = self.trackers[:self.num_active_trackers, :2]
                glimpse_loc = torch.tensor([y, x], device=self.trackers.device, dtype=torch.float32)
                distances = torch.norm(active_locs - glimpse_loc, dim=1)
                min_dist, min_idx = torch.min(distances, dim=0)
                if min_dist.item() < self.spatial_threshold:
                    matched_tracker_idx = min_idx.item()

            if matched_tracker_idx != -1:
                assigned_ids.append(int(self.trackers[matched_tracker_idx, 2].item()))
            else:
                new_sym = it_module.force_recruit()
                if self.num_active_trackers < self.max_trackers:
                    idx = self.num_active_trackers
                    self.trackers[idx, 0] = y
                    self.trackers[idx, 1] = x
                    self.trackers[idx, 2] = new_sym
                    self.trackers[idx, 3] = 1.0
                    self.num_active_trackers += 1
                assigned_ids.append(new_sym)

        return assigned_ids

    def forward(self, fovea_coords, winner_ids, winner_scores):
        cy_px_list, cx_px_list = fovea_coords
        N = len(cy_px_list)

        self.priority_map *= 0.99

        for n in range(N):
            y, x = cy_px_list[n].item(), cx_px_list[n].item()
            current_sym = winner_ids[n].item()
            score = winner_scores[n].item()

            if score < 0.1:
                continue
                
            matched_tracker_idx = -1
            if self.num_active_trackers > 0:
                active_locs = self.trackers[:self.num_active_trackers, :2]
                glimpse_loc = torch.tensor([y, x], device=device, dtype=torch.float32)
                
                distances = torch.norm(active_locs - glimpse_loc, dim=1)
                min_dist, min_idx = torch.min(distances, dim=0)

                if min_dist.item() < self.spatial_threshold:
                    matched_tracker_idx = min_idx.item()

            if matched_tracker_idx != -1:
                alpha = 0.5
                self.trackers[matched_tracker_idx, 0] = (1 - alpha) * self.trackers[matched_tracker_idx, 0] + alpha * y
                self.trackers[matched_tracker_idx, 1] = (1 - alpha) * self.trackers[matched_tracker_idx, 1] + alpha * x
                self.trackers[matched_tracker_idx, 2] = current_sym
            else:
                if self.num_active_trackers < self.max_trackers:
                    new_idx = self.num_active_trackers
                    self.trackers[new_idx, 0] = y
                    self.trackers[new_idx, 1] = x
                    self.trackers[new_idx, 2] = current_sym
                    self.trackers[new_idx, 3] = 1.0
                    self.num_active_trackers += 1

        return self.priority_map, self.trackers[:self.num_active_trackers]

    def get_relational_vectors(self):
        """Computes pairwise spatial vectors (dy, dx) between all active physical objects"""
        if self.num_active_trackers < 2:
            return {}
        
        locs = self.trackers[:self.num_active_trackers, :2]
        ids = self.trackers[:self.num_active_trackers, 2].long()
        
        vectors = {}
        for i in range(self.num_active_trackers):
            for j in range(self.num_active_trackers):
                if i != j:
                    dy = locs[j, 0].item() - locs[i, 0].item()
                    dx = locs[j, 1].item() - locs[i, 1].item()
                    vectors[f"Tracker_{i}(S{ids[i].item()}) -> Tracker_{j}(S{ids[j].item()})"] = (dy, dx)
        return vectors

# ==========================================
# Mental Imaging (Mind's Eye)
# ==========================================

class MentalImaging(nn.Module):
    def __init__(self, max_symbols, v4_weights, v2_weights, v1_weights, canvas_size=256, fovea_px=32, v2_dim=62):
        super().__init__()
        self.canvas_size = canvas_size
        self.fovea_px = fovea_px
        self.v2_dim = v2_dim
        self.v4_weights = v4_weights
        self.v2_weights = v2_weights
        self.v1_weights = v1_weights
        
        self.decay = 0.995
        self.colors = self._generate_dynamic_palette(max_symbols)
        self.register_buffer('canvas', torch.zeros((3, canvas_size, canvas_size), device=device))

    def _generate_dynamic_palette(self, n):
        # Golden ratio conjugate to ensure visually distinct colors dynamically
        cols = []
        h = 0.0
        golden_ratio_conjugate = 0.618033988749895
        for _ in range(n):
            h += golden_ratio_conjugate
            h %= 1.0
            cols.append([
                math.cos(h * 2 * math.pi) * 0.4 + 0.6,
                math.cos((h + 0.33) * 2 * math.pi) * 0.4 + 0.6,
                math.cos((h + 0.66) * 2 * math.pi) * 0.4 + 0.6,
            ])
        return torch.tensor(cols, dtype=torch.float32, device=device)


    def forward(self, active_trackers, it_memory, num_recruited):
        self.canvas *= self.decay

        if num_recruited == 0 or active_trackers.shape[0] == 0:
            return self.canvas

        for t in range(active_trackers.shape[0]):
            fy = active_trackers[t, 0].item()
            fx = active_trackers[t, 1].item()
            sid = int(active_trackers[t, 2].item())
            

            w = 1.0
            color = self.colors[sid].view(3, 1, 1)
            proto = it_memory[sid]
            
            v4_recon = F.relu(proto.unsqueeze(0) @ self.v4_weights)
            gist_spatial = v4_recon.view(1, 32, 5, 5)
            v2_recon = F.interpolate(gist_spatial, size=(self.v2_dim, self.v2_dim), mode='bilinear', align_corners=False)
            
            coord_scale_v2 = self.v2_dim / self.canvas_size
            fy_v2, fx_v2 = fy * coord_scale_v2, fx * coord_scale_v2
            gy = torch.arange(self.v2_dim, dtype=torch.float32, device=device)
            gx = torch.arange(self.v2_dim, dtype=torch.float32, device=device)
            sigma = self.v2_dim * 0.25
            gauss = torch.exp(-((gy - fy_v2)**2).unsqueeze(1) / (2*sigma**2) - ((gx - fx_v2)**2).unsqueeze(0) / (2*sigma**2))
            
            v2_recon = v2_recon * gauss.unsqueeze(0).unsqueeze(0)

            v1_recon = F.conv_transpose2d(v2_recon, self.v2_weights, stride=2)
            v1_recon = F.pad(v1_recon, (0, 1, 0, 1))
            v1_recon = F.leaky_relu(v1_recon, 0.1)

            retina_recon = F.conv_transpose2d(v1_recon, self.v1_weights, stride=2)
            retina_recon = F.avg_pool2d(retina_recon, kernel_size=3, stride=1, padding=1)

            if retina_recon.shape[2] != self.canvas_size or retina_recon.shape[3] != self.canvas_size:
                retina_recon = F.interpolate(retina_recon, size=(self.canvas_size, self.canvas_size), mode='bilinear', align_corners=False)

            mask = F.relu(retina_recon[0].mean(dim=0))
            mask = mask ** 2
            
            if mask.max() > 1e-4:
                mask = mask / mask.max()
                self.canvas += w * color * mask

        self.canvas = torch.clamp(self.canvas, 0, 1)
        return self.canvas

# =========
# CORTEX
# =========

class VisualCortex(nn.Module):
    def __init__(self, action_dim=26):
        super().__init__()
        self.action_dim = action_dim
        self.v1 = BioConv2d(1, 16, kernel_size=4, stride=2, lr=1e-5, is_plastic=True)
        self.v2 = BioConv2d(16, 32, kernel_size=4, stride=2, lr=1e-5, is_plastic=True)
        self.ach = AcetylcholineGate(num_channels=32, threshold=0.04)

        self.fovea_px = 32
        self.fovea = Fovea(fovea_px=self.fovea_px, retina_size=256, v2_size=62)
        self.v2_size = 62
        self.gist_pool_size = 5
        self.gist_flat_dim = 32 * self.gist_pool_size * self.gist_pool_size

        self.v4 = BioLinear(in_features=self.gist_flat_dim, out_features=256, lr=1e-5, trace_decay=0.7)
        self.v5 = V5(in_features=self.gist_flat_dim, out_features=256, lr=1e-5)

        self.max_symbols = 50
        self.max_trackers = 20
        self.it = InferotemporalCortex(
            visual_dim=256, max_symbols=self.max_symbols, lr_memory=1e-2,
            action_dim=action_dim, vigilance=0.95, v5_threshold=0.015
        )
        
        self.parietal = ParietalCortex(canvas_size=256, max_trackers=self.max_trackers)

        self.minds_eye = MentalImaging(
            max_symbols=self.max_symbols, v4_weights=self.v4.weight, v2_weights=self.v2.weight,
            v1_weights=self.v1.weight, canvas_size=256, fovea_px=self.fovea_px, v2_dim=self.v2_size,
        )

    def forward(self, x, action_vector=None):
        v1_out, _ = self.v1(x)
        v1_out = v1_out / (v1_out.max() + 1e-6) * 2.0

        v2_out, _ = self.v2(v1_out)
        v2_out = v2_out / (v2_out.max() + 1e-6) * 2.0

        gated_v2, ach_gate = self.ach(v2_out)
        gated_v2 = gated_v2 / (gated_v2.max() + 1e-6) * 2.0

        # 1. Local Attention
        fovea_patch, coords_px, batch_indices = self.fovea(x, ach_gate)

        # 2. Global Pathway
        gist_v2_global = F.interpolate(gated_v2, size=(self.gist_pool_size, self.gist_pool_size), mode='bilinear', align_corners=False)
        gist_flat_global = gist_v2_global.view(1, -1)
        
        v5_out = self.v5(gist_flat_global)
        v5_motion_energy = v5_out.abs().mean().item() * 2.0

        # 3. Local Pathway
        v1_fov, _ = self.v1(fovea_patch)
        v2_fov, _ = self.v2(v1_fov)
        gist_v2_fov = F.interpolate(v2_fov, size=(self.gist_pool_size, self.gist_pool_size), mode='bilinear', align_corners=False)
        
        gist_flat_fov = gist_v2_fov.view(fovea_patch.shape[0], -1)

        v4_out, _ = self.v4(gist_flat_fov)
        noise_threshold = 0.1
        v4_out_masked = v4_out * (v4_out > noise_threshold).float()

        forced_symbol_ids = self.parietal.assign_symbol_ids(coords_px, self.it)

        winner_ids, winner_scores, pop_activations = self.it(v4_out_masked, v5_motion_energy, action_vector, forced_symbol_ids=forced_symbol_ids)


        priority_map, active_trackers = self.parietal(coords_px, winner_ids, winner_scores)
        
        vectors = self.parietal.get_relational_vectors()
        if len(vectors) > 0:
            pass

        mental_canvas = self.minds_eye(active_trackers, self.it.symbol_memory, self.it.num_recruited)

        if self.it.num_recruited > 0:
            winning_proto = self.it.symbol_memory[winner_ids]
            pred_v4_raw = winning_proto * 0.5
            act_max, pred_max = v4_out.max() + 1e-6, pred_v4_raw.abs().max() + 1e-6
            pred_v4 = pred_v4_raw * (act_max / pred_max)
            v4_pred_err = (v4_out - pred_v4).abs().mean().item()
        else:
            v4_pred_err = v4_out.abs().mean().item()

        return {
            "Retina": x, "V1": v1_out, "GatedV2": gated_v2, "AChGate": ach_gate,
            "FoveaPatch": fovea_patch, "FoveaCoords": coords_px, "V4": v4_out,
            "V5": v5_out, "IT": pop_activations, "Symbol_ID": winner_ids,
            "Symbol_Score": winner_scores, "V5_Energy": v5_motion_energy,
            "V4_Err": v4_pred_err, "MindsEye": mental_canvas,
            "ParietalMap": priority_map,
            "RelationalVectors": vectors
        }

# ================================
# SYNTHETIC EDITABLE ENVIRONMENT
# ================================

def generate_editable_frame(typed_text, size=256):
    img = Image.new('L', (size, size), color=20)
    draw = ImageDraw.Draw(img)
    try: font = ImageFont.truetype("Courier", 36)
    except IOError: font = ImageFont.load_default()
    display_text = "> " + typed_text + "_"
    draw.text((20, int(size / 2) - 20), display_text, fill=220, font=font)

    tensor = torch.from_numpy(npx.array(img)).float() / 255.0
    tensor += torch.rand_like(tensor) * 0.05
    return torch.clamp(tensor, 0, 1).view(1, 1, size, size).to(device)

def format_activation_for_plot(tensor):
    data = tensor[0].cpu().numpy() if tensor.dim() == 4 else tensor.cpu().numpy()
    if data.ndim == 3:
        C, H, W = data.shape
        grid_size = math.ceil(math.sqrt(C))
        canvas = npx.zeros((grid_size * H, grid_size * W))
        for i in range(C):
            row, col = i // grid_size, i % grid_size
            canvas[row * H:(row + 1) * H, col * W:(col + 1) * W] = data[i]
        return canvas
    elif data.ndim == 2: return data
    else:
        size = math.ceil(math.sqrt(data.shape[0]))
        return npx.pad(data, (0, size ** 2 - data.shape[0])).reshape(size, size)

# ==============
# SIMULATION
# ==============

def run_simulation():
    cortex = VisualCortex(action_dim=26).to(device)
    cortex.train()

    plt.ion()
    fig = plt.figure(figsize=(34, 9))
    fig.canvas.manager.set_window_title("Sensorimotor Loop [v4 — Dorsal Stream & Parietal Cortex]")

    # --- Frontal ---
    ax_env = plt.subplot2grid((2, 11), (0, 0), rowspan=2, colspan=2)
    ax_env.set_title("Retina (Perception)")
    ax_env.axis('off')

    ax_ach = plt.subplot2grid((2, 11), (0, 2)); ax_ach.set_title("ACh Gate"); ax_ach.axis('off')
    ax_gv2 = plt.subplot2grid((2, 11), (1, 2)); ax_gv2.set_title("Gated V2"); ax_gv2.axis('off')
    ax_fov = plt.subplot2grid((2, 11), (0, 3)); ax_fov.set_title("Fovea"); ax_fov.axis('off')
    ax_v4  = plt.subplot2grid((2, 11), (1, 3)); ax_v4.set_title("V4"); ax_v4.axis('off')
    ax_v5  = plt.subplot2grid((2, 11), (0, 4)); ax_v5.set_title("V5"); ax_v5.axis('off')
    
    ax_it = plt.subplot2grid((2, 11), (1, 4))
    ax_it.set_title("Dynamic IT Population")
    ax_it.axis('off')

    ax_mind = plt.subplot2grid((2, 11), (0, 5), rowspan=2, colspan=3)
    ax_mind.set_title("Mental Imaging")
    ax_mind.axis('off')

    # --- Dorsal ---
    ax_pc_map = plt.subplot2grid((2, 11), (0, 8), rowspan=1, colspan=3)
    ax_pc_map.set_title("Parietal (LIP): Spatiotopic Map")
    ax_pc_map.axis('off')

    ax_pc_graph = plt.subplot2grid((2, 11), (1, 8), rowspan=1, colspan=3)
    ax_pc_graph.set_title("Parietal (AIP): Relational Graph")
    ax_pc_graph.set_facecolor('#111111')
    
    ax_pc_graph.set_xlim(0, 256)
    ax_pc_graph.set_ylim(256, 0)
    ax_pc_graph.set_xticks([])
    ax_pc_graph.set_yticks([])

    img_plots = {}
    img_plots["Env"]  = ax_env.imshow(npx.zeros((256, 256)), cmap='gray', vmin=0, vmax=1)
    img_plots["ACh"]  = ax_ach.imshow(npx.zeros((62, 62)), cmap='hot', vmin=0, vmax=1)
    img_plots["GV2"]  = ax_gv2.imshow(npx.zeros((15, 15)), cmap='magma')
    img_plots["Fov"]  = ax_fov.imshow(npx.zeros((32, 32)), cmap='gray', vmin=0, vmax=1)
    img_plots["V4"]   = ax_v4.imshow(npx.zeros((16, 16)), cmap='magma')
    img_plots["V5"]   = ax_v5.imshow(npx.zeros((16, 16)), cmap='magma')
    img_plots["IT"]   = ax_it.imshow(npx.zeros((5, 10)), cmap='magma', vmin=0, vmax=1)
    img_plots["Mind"] = ax_mind.imshow(npx.zeros((256, 256, 3)))

    img_plots["PC_Map"] = ax_pc_map.imshow(npx.zeros((256, 256)), cmap='viridis')

    fovea_rect = patches.Rectangle((0, 0), 8, 8, linewidth=2, edgecolor='cyan', facecolor='none')
    ax_ach.add_patch(fovea_rect)

    plt.tight_layout()
    print("Starting simulation...")

    step, current_text, last_action_vector = 0, "", None

    while plt.fignum_exists(fig.number):
        action_vector = None
        if step % 500 == 0 and step > 0:
            char_idx = npx.random.randint(0, 3)
            char_to_type = chr(ord('A') + char_idx)
            action_vector = torch.zeros((1, 26), device=device)
            action_vector[0, char_idx] = 1.0
            current_text = (current_text + char_to_type)[-8:]
            print(f"\n--- Motor Action. Typed: '{char_to_type}' ---")

        retina_input = generate_editable_frame(current_text, size=256)
        activations = cortex(retina_input, action_vector=last_action_vector)
        last_action_vector = action_vector

        if step % 50 == 0 or action_vector is not None:
            tag = "[EVENT] " if action_vector is not None else ""
            sym_id = activations['Symbol_ID'][0].item()
            sym_score = activations['Symbol_Score'][0].item()
            v5_energy = activations['V5_Energy']
            active_syms = cortex.it.num_recruited
            firing_syms = (activations['IT'][0] > 0.02).sum().item() if active_syms > 0 else 0
            
            print(f"{tag}Step {step:04d} | Recruited: {active_syms}/50 | Firing: {firing_syms} "
                  f"| Winner ID: {sym_id} (sim: {sym_score:.3f}) | V5 Energy: {v5_energy:.4f}")

        # ── Visualisation Updates ──
        img_plots["Env"].set_data(activations["Retina"][0, 0].cpu().numpy())
        
        ach_data = activations["AChGate"][0, 0].cpu().numpy()
        img_plots["ACh"].set_data(ach_data); img_plots["ACh"].set_clim(0, ach_data.max() + 1e-5)
        
        cy_px, cx_px = activations["FoveaCoords"]
        box_y, box_x = cy_px[0].item() * (62/256) - 4, cx_px[0].item() * (62/256) - 4
        fovea_rect.set_xy((max(0, box_x), max(0, box_y)))

        gv2_data = format_activation_for_plot(activations["GatedV2"])
        img_plots["GV2"].set_data(gv2_data); img_plots["GV2"].set_clim(gv2_data.min(), gv2_data.max() + 1e-5)
        
        img_plots["Fov"].set_data(activations["FoveaPatch"][0, 0].cpu().numpy())

        for name in ["V4", "V5"]:
            act_data = format_activation_for_plot(activations[name])
            img_plots[name].set_data(act_data); img_plots[name].set_clim(act_data.min(), act_data.max() + 1e-5)

        pop_data = npx.zeros(50)
        num_recruited = cortex.it.num_recruited
        if num_recruited > 0:
            pop_data[:num_recruited] = activations["IT"][0].cpu().numpy()
        pop_grid = pop_data.reshape(5, 10)
        img_plots["IT"].set_data(pop_grid); img_plots["IT"].set_clim(0, pop_grid.max() + 1e-5)

        mind_data = activations["MindsEye"].permute(1, 2, 0).cpu().numpy()
        img_plots["Mind"].set_data(mind_data)
        
        pc_map_data = activations["ParietalMap"][0, 0].cpu().numpy()
        img_plots["PC_Map"].set_data(pc_map_data)
        img_plots["PC_Map"].set_clim(0, pc_map_data.max() + 1e-5)


        ax_pc_graph.clear()
        ax_pc_graph.set_title("Parietal (AIP): Relational Graph")
        ax_pc_graph.set_facecolor('#111111')
        ax_pc_graph.set_xlim(0, 256)
        ax_pc_graph.set_ylim(256, 0)
        ax_pc_graph.set_xticks([])
        ax_pc_graph.set_yticks([])

        if cortex.parietal.num_active_trackers > 0:
            active_trackers = cortex.parietal.trackers[:cortex.parietal.num_active_trackers].cpu().numpy()

            for i in range(len(active_trackers)):
                for j in range(len(active_trackers)):
                    if i != j:
                        ax_pc_graph.plot([active_trackers[i,1], active_trackers[j,1]],
                                         [active_trackers[i,0], active_trackers[j,0]], 'gray', alpha=0.3)
            
            for i, tracker in enumerate(active_trackers):
                y, x, sid, _ = tracker
                ax_pc_graph.plot(x, y, 'wo', markersize=8)
                ax_pc_graph.text(x+5, y+5, f"T{i}(S{int(sid)})", color='cyan')


        plt.pause(0.01)
        step += 1

        if step % 50 == 0:
            cortex.v4.consolidate()

if __name__ == "__main__":
    run_simulation()
