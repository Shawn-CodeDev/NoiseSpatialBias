import hashlib
import numpy as np
import torch


DIRECTIONS = {"left of": (-1, 0), "right of": (1, 0), "above": (0, -1), "below": (0, 1)}
FIXED = {"pp": (1, 1), "pm": (1, -1), "mp": (-1, 1), "mm": (-1, -1)}


def seed_for(*parts):
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def gaussian(seed):
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn((1, 16, 128, 128), dtype=torch.bfloat16, generator=generator)


def input_digest(latent):
    values = latent.detach().cpu().float().contiguous().numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def patch_projection(latent, mask):
    blocks = latent.float().reshape(1, 16, 16, 8, 16, 8).transpose(3, 4)
    projected = (blocks * mask).mean((-1, -2), keepdim=True) * mask
    return projected.transpose(3, 4).reshape_as(latent)


def exchange(first, second):
    a, b = first.float(), second.float()
    signs = 1.0 - 2 * (torch.arange(8) % 2)
    checker = signs[:, None] * signs[None, :]
    mean_a = patch_projection(a, torch.ones_like(checker))
    mean_b = patch_projection(b, torch.ones_like(checker))
    return {
        "AA": first,
        "BB": second,
        "BA": (mean_b + (a - mean_a)).bfloat16(),
        "AB": (mean_a + (b - mean_b)).bfloat16(),
        "C": (a + patch_projection(b - a, checker)).bfloat16(),
    }


def noise_grid(latent, direction):
    cells = latent.float().numpy().reshape(16, 8, 16, 8, 16).astype(np.float64)
    grid = cells.sum((2, 4)) / 16
    x, y = DIRECTIONS[direction]
    if y:
        grid = grid.swapaxes(-2, -1)
    if x + y < 0:
        grid = grid[..., ::-1]
    return grid.astype(np.float32)


def unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= np.finfo(float).eps:
        raise ValueError("A finite nonzero direction is required.")
    return vector / norm


def spatial_axis(direction):
    x, y = DIRECTIONS[direction]
    coord = np.arange(128) // 16 - 3.5
    return unit(x * coord[None, :] + y * coord[:, None])


def basis(noun_direction, direction, control_seed):
    noun = np.asarray(noun_direction, dtype=np.float64)
    if noun.shape != (16,) or not np.isclose(np.linalg.norm(noun), 1., atol=1e-10, rtol=0):
        raise ValueError("The noun direction must be a unit vector with 16 channels.")
    control = np.random.default_rng(control_seed).normal(size=16)
    control = unit(control - control.dot(noun) * noun)
    channels = np.stack([noun, control])
    return (channels[:, :, None, None] * spatial_axis(direction)).reshape(2, -1)


def projections(latent, axes):
    return axes @ latent.float().numpy().astype(np.float64).ravel()


def intervene(latent, axes, arm, dose=2.0):
    z = latent.float().numpy().astype(np.float64).ravel()
    initial = axes @ z
    if arm in FIXED:
        if not np.isfinite(dose) or dose <= 0:
            raise ValueError("Dose must be positive and finite.")
        residual = z - initial @ axes
        edited = residual + (dose * np.asarray(FIXED[arm])) @ axes
    elif arm in ("noun", "ortho"):
        index = 0 if arm == "noun" else 1
        edited = z - 2 * initial[index] * axes[index]
    else:
        raise ValueError(f"Unknown intervention {arm}")
    return torch.from_numpy(edited).reshape_as(latent).float().bfloat16()
