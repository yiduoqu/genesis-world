"""Checkpoint the native EMPM rollout without retaining a grid per substep."""

from __future__ import annotations

from math import isqrt
from weakref import proxy

import torch
import warp as wp
from empm_contact import apply_differentiable_contact, cache_grid_velocity, enforce_grid_domain
from warp_mpm.mpm_solver_diff import MPMStateStruct


def particle_state(state):
    return state.particle_x, state.particle_v, state.particle_F_trial, state.particle_C


class ParticleHistory:
    def __init__(self, state, length):
        self.arrays = tuple(wp.empty(length * len(a), dtype=a.dtype, device=a.device) for a in particle_state(state))

    def save(self, index, state):
        for history, a in zip(self.arrays, particle_state(state), strict=True):
            wp.copy(history, a, dest_offset=index * len(a), count=len(a))

    def load(self, index, state):
        for history, a in zip(self.arrays, particle_state(state), strict=True):
            wp.copy(a, history, src_offset=index * len(a), count=len(a))


class OfflineRollout:
    """Differentiate through every native integration step using particle checkpoints."""

    def __init__(self, engine, contact, steps_per_frame, lower_bound, upper_bound):
        self.device = engine.device
        self.dt = engine.sim_dt
        self.solver = engine.mpm_solver
        self.model = engine.mpm_model
        source = engine.mpm_state
        # G2P only writes particle state to B. Allocate the actual grid once
        # on A and share the immutable per-particle material data.
        self.a = MPMStateStruct()
        self.b = MPMStateStruct()
        for state in (self.a, self.b):
            state.init(len(source.particle_x), device=self.device, requires_grad=True)
            state.particle_vol = source.particle_vol
            state.particle_density = source.particle_density
            state.particle_mass = source.particle_mass
            state.particle_selection = source.particle_selection
        for dst, src in zip(particle_state(self.a), particle_state(source), strict=True):
            wp.copy(dst, src)
        wp.copy(self.b.particle_F_trial, source.particle_F_trial)
        self.model.E = wp.clone(self.model.E, requires_grad=True)
        self.model.nu = wp.clone(self.model.nu, requires_grad=True)
        self.model.mu = wp.clone(self.model.mu, requires_grad=True)
        self.model.lam = wp.clone(self.model.lam, requires_grad=True)
        shape = self.model.grid_dim_x, self.model.grid_dim_y, self.model.grid_dim_z
        self.a.grid_m = wp.zeros(shape, dtype=float, device=self.device, requires_grad=True)
        self.a.grid_v_in = wp.zeros(shape, dtype=wp.vec3, device=self.device, requires_grad=True)
        self.a.grid_v_out = wp.zeros(shape, dtype=wp.vec3, device=self.device, requires_grad=True)
        self.contact = contact
        contact.grid_velocity_before_contact = wp.zeros(shape, dtype=wp.vec3, device=self.device, requires_grad=True)
        self.solver.grid_postprocess[:] = [cache_grid_velocity, apply_differentiable_contact]
        self.solver.collider_params[:] = [contact, contact]
        self.active_tape = None
        rollout = proxy(self)

        def record_velocity_overwrite(time, dt, contact):
            # Warp 1.8 keeps the overwritten nodes' adjoints on array stores.
            # Clear them before propagating through the pre-contact velocity.
            if rollout.active_tape is not None:
                grid_velocity = rollout.a.grid_v_out
                rollout.active_tape.record_func(grid_velocity.grad.zero_, [grid_velocity])

        self.solver.modify_bc[:] = [record_velocity_overwrite, None]
        self.lower_bound = lower_bound
        self.upper_bound = wp.vec3(*upper_bound)
        self.boundary_hit = wp.zeros(1, dtype=int, device=self.device)
        self.steps_per_frame = steps_per_frame
        self.initial = ParticleHistory(self.a, 1)
        self.initial.save(0, self.a)

    def step(self, index):
        self.contact.step.fill_(index)
        self.solver.time = index * self.dt
        self.solver.p2g2p_differentiable(self.model, self.a, self.b, self.dt, device=self.device)

    def advance(self, index):
        self.step(index)
        wp.launch(
            enforce_grid_domain,
            dim=len(self.b.particle_x),
            inputs=[self.b.particle_x, self.lower_bound, self.upper_bound, self.boundary_hit],
            device=self.device,
        )
        for dst, src in zip(particle_state(self.a), particle_state(self.b), strict=True):
            wp.copy(dst, src)

    @torch.no_grad()
    def loss_and_gradient(self, young_mpa, poisson, measurements, marker_ids, marker_weights, shift, *, backward=True):
        """Return the loss and its gradient with respect to shared E (MPa) and nu."""
        model, a, b = self.model, self.a, self.b
        self.solver.set_E_nu(model, young_mpa * 1e6, poisson, device=self.device)
        self.solver.prepare_mu_lam(model, a, device=self.device)
        self.initial.load(0, a)
        self.boundary_hit.zero_()
        frame_count = len(measurements) - 1
        # Balance saved block starts against the temporary particle history
        # of a single block. The grid workspace is reused at every step.
        block_size = min(self.steps_per_frame, isqrt(frame_count * self.steps_per_frame))
        block_starts = range(0, self.steps_per_frame, block_size)
        checkpoints = ParticleHistory(a, frame_count * len(block_starts)) if backward else None
        points = []
        for frame in range(frame_count):
            frame_start = frame * self.steps_per_frame
            for block, start in enumerate(block_starts):
                if checkpoints is not None:
                    checkpoints.save(frame * len(block_starts) + block, a)
                stop = min(start + block_size, self.steps_per_frame)
                for index in range(frame_start + start, frame_start + stop):
                    self.advance(index)
            x = wp.to_torch(a.particle_x)
            points.append((x[marker_ids] * marker_weights).sum(dim=-2) - shift)

        points = torch.stack(points)
        if self.boundary_hit.numpy()[0] or not torch.isfinite(points).all():
            raise FloatingPointError("EMPM rollout left the grid or produced nonfinite marker positions")

        if not backward:
            return offline_loss(points, measurements[1:]).item(), None

        with torch.enable_grad():
            points.requires_grad_()
            objective = offline_loss(points, measurements[1:])
            (marker_grad,) = torch.autograd.grad(objective, points)

        history = ParticleHistory(a, block_size)
        adjoints = tuple(wp.zeros_like(p, requires_grad=False) for p in particle_state(a))
        # Accumulate material derivatives across the entire rollout before
        # propagating them through the native E, nu to Lamé parameter map.
        mu_grad = wp.zeros_like(model.mu, requires_grad=False)
        lam_grad = wp.zeros_like(model.lam, requires_grad=False)
        mu_total, lam_total = wp.to_torch(mu_grad), wp.to_torch(lam_grad)
        per_step_mu, per_step_lam = wp.to_torch(model.mu.grad), wp.to_torch(model.lam.grad)
        x_adjoint = wp.to_torch(adjoints[0])
        for frame in reversed(range(frame_count)):
            contribution = (marker_grad[frame, :, None] * marker_weights).reshape(-1, 3)
            x_adjoint.index_add_(0, marker_ids.flatten(), contribution)
            frame_start = frame * self.steps_per_frame
            for block in reversed(range(len(block_starts))):
                checkpoints.load(frame * len(block_starts) + block, a)
                start = block_starts[block]
                length = min(block_size, self.steps_per_frame - start)
                for offset in range(length):
                    history.save(offset, a)
                    self.advance(frame_start + start + offset)
                for offset in reversed(range(length)):
                    history.load(offset, a)
                    tape = wp.Tape()
                    self.active_tape = tape
                    with tape:
                        self.step(frame_start + start + offset)
                    self.active_tape = None
                    tape.backward(grads=dict(zip(particle_state(b), adjoints, strict=True)))
                    mu_total.add_(per_step_mu)
                    lam_total.add_(per_step_lam)
                    for adjoint, p in zip(adjoints, particle_state(a), strict=True):
                        wp.copy(adjoint, p.grad)
                    tape.zero()

        material_tape = wp.Tape()
        with material_tape:
            self.solver.prepare_mu_lam(model, a, device=self.device)
        material_tape.backward(grads={model.mu: mu_grad, model.lam: lam_grad})
        d_young_mpa = 1e6 * wp.to_torch(model.E.grad).sum()
        d_poisson = wp.to_torch(model.nu.grad).sum()
        gradient = torch.stack((d_young_mpa, d_poisson))
        material_tape.zero()
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("EMPM backward produced nonfinite material gradients")
        return objective.item(), gradient


def offline_loss(predicted, measured):
    """Paper Eq. 8 over the available point cloud and its labeled tracks."""
    pairwise_squared = (predicted[:, :, None] - measured[:, None, :]).square().sum(dim=-1)
    chamfer = pairwise_squared.amin(dim=-1).mean(dim=-1) + pairwise_squared.amin(dim=-2).mean(dim=-1)
    tracking = (predicted - measured).square().sum(dim=-1).sum(dim=-1)
    return (chamfer + tracking).sum()
