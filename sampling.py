import math
import re

import numpy as np
import torch

from noise import DIRECTIONS

WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)


def options(model, entry, seed):
    result = dict(
        prompt=entry['prompt'],
        height=1024,
        width=1024,
        num_inference_steps=28,
        generator=torch.Generator('cpu').manual_seed(seed),
        output_type='latent',
        return_dict=True
    )
    if model == 'sd35m':
        result.update(negative_prompt='', guidance_scale=4.5, max_sequence_length=256)
    else:
        result.update(guidance_scale=3.5, true_cfg_scale=1., max_sequence_length=512)
    return result


def decode(pipe, model, latent):
    if model == 'fluxdev':
        latent = pipe._unpack_latents(latent, 1024, 1024, pipe.vae_scale_factor)
    latent = latent / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    pixels = pipe.vae.decode(latent.to(pipe.vae.dtype), return_dict=False)[0]
    if not torch.isfinite(pixels).all():
        raise ValueError('Nonfinite native VAE pixels')
    return pipe.image_processor.postprocess(pixels, output_type='pil')[0]


def spatial_coordinate(n_image, direction, device=None):
    if direction not in DIRECTIONS:
        raise ValueError('Unknown semantic direction')
    side = math.isqrt(n_image)
    if side * side != n_image or side < 2 or side % 2:
        raise ValueError('Need an even square query grid')
    x = torch.arange(side, device=device, dtype=torch.float32) - (side - 1) / 2
    y = x.clone()
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    ex, ey = DIRECTIONS[direction]
    projection = (ex * xx + ey * yy).flatten()
    return projection / projection.abs().mean()


def extract_q_k_selected(
    attn, model, hidden_states, encoder_hidden_states, selected_idx, image_rotary_emb
):
    q = attn.to_q(hidden_states[-1:])
    k = attn.add_k_proj(encoder_hidden_states[-1:, selected_idx])
    if model == "sd35m":
        q = q.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        k = k.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_added_k is not None:
            k = attn.norm_added_k(k)
    else:
        from diffusers.models.embeddings import apply_rotary_emb
        q = attn.norm_q(q.unflatten(-1, (attn.heads, -1)))
        k = attn.norm_added_k(k.unflatten(-1, (attn.heads, -1)))
        n_text = encoder_hidden_states.shape[1]
        n_image = hidden_states.shape[1]
        image_rope = tuple(v[n_text:n_text + n_image] for v in image_rotary_emb)
        sel_rope = tuple(v[selected_idx] for v in image_rotary_emb)
        q = apply_rotary_emb(q, image_rope, sequence_dim=1).transpose(1, 2)
        k = apply_rotary_emb(k, sel_rope, sequence_dim=1).transpose(1, 2)
    return q[0], k[0]


def canonical(b, direction):
    z = b.mean(0).reshape(64, 64)
    if direction in ('above', 'below'):
        z = z.T
    if direction in ('above', 'left of'):
        z = z.flip(-1)
    return z.reshape(8, 8, 8, 8).mean((1, 3))


def role_tokens(tokenizer, metadata, model):
    reference, target = metadata["reference"], metadata["target"]
    direction = metadata["direction"]
    prompt = metadata["prompt"]
    end = prompt.index(" " + direction + " ")
    start = end - len(target)
    tail = len(prompt) - len(reference)
    if prompt[start:end] != target or prompt[tail:] != reference:
        raise ValueError("Unexpected position template.")
    tokens = tokenizer(
        prompt,
        padding="max_length",
        max_length=256 if model == "sd35m" else 512,
        truncation=True,
        add_special_tokens=True,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        return_attention_mask=True
    )
    prefix = 77 if model == "sd35m" else 0
    offsets = tokens["offset_mapping"]
    special = set(tokenizer.all_special_ids)
    spans = [m.span() for m in WORD.finditer(prompt)]
    prefix_end = len("a photo of") if prompt.startswith("a photo of ") else len("a photograph showing")
    spans.extend([(0, prefix_end), (start, end), (tail, len(prompt))])
    allowed = [
        i for i, (a, b) in enumerate(offsets)
        if b > a and tokens["attention_mask"][i] and not tokens["special_tokens_mask"][i]
        and tokens["input_ids"][i] not in special and any(a < y and b > x for x, y in spans)
    ]

    def role(first, last):
        indices = [j for j, i in enumerate(allowed) if offsets[i][0] < last and offsets[i][1] > first]
        chars = {pos for j in indices for pos in range(*offsets[allowed[j]])}
        if not all(i in chars for i in range(first, last) if not prompt[i].isspace()):
            raise ValueError("An object span was truncated or could not be aligned.")
        return indices

    return [i + prefix for i in allowed], [role(start, end), role(tail, len(prompt))], direction


def contrast(q, k, roles):
    logits = (q.float() @ k.float().transpose(-1, -2)) * q.shape[-1]**-0.5

    def pooled(indices):
        values = logits[:, :, indices]
        if len(indices) == 1:
            return values[..., 0]
        return torch.logsumexp(values, -1) - math.log(len(indices))

    return pooled(roles[0]) - pooled(roles[1])


@torch.inference_mode()
def generate(checkpoint, spec, latent, destination):
    if not torch.cuda.is_available():
        raise RuntimeError("Sampling requires a CUDA device.")
    from diffusers import FluxPipeline, StableDiffusion3Pipeline

    model = spec["model"]
    flux = model == "fluxdev"
    torch.backends.cuda.matmul.allow_tf32 = False
    metadata = spec["request"]
    arguments = options(model, metadata, spec["seed"])
    arguments["num_inference_steps"] = spec["steps"]
    settings = dict(torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True)
    if flux:
        pipe = FluxPipeline.from_pretrained(checkpoint, **settings).to("cuda")
        initial = pipe._pack_latents(latent, 1, 16, 128, 128)
        assert torch.equal(pipe._unpack_latents(initial, 1024, 1024, pipe.vae_scale_factor), latent)
    else:
        pipe = StableDiffusion3Pipeline.from_pretrained(checkpoint, device_map="cuda", **settings)
        initial = latent
    arguments["latents"] = initial
    pipe.transformer.eval()
    tokenizer = pipe.tokenizer_2 if flux else pipe.tokenizer_3
    selected, roles, direction = role_tokens(tokenizer, metadata, model)
    u = spatial_coordinate(4096, direction, "cuda")
    u -= u.mean()
    observations = []
    grids = []

    def check_input(module, args, kwargs):
        if not observations:
            actual = kwargs["hidden_states"][-1:]
            assert actual.dtype == initial.dtype and torch.equal(actual.cpu(), initial)

    def capture(module, args, kwargs):
        image = args[0] if args else kwargs["hidden_states"]
        q, k = extract_q_k_selected(
            module, model, image, kwargs["encoder_hidden_states"], selected,
            kwargs.get("image_rotary_emb")
        )
        b = contrast(q, k, roles)
        observations.append(2 * (u * (b - b.mean(-1, keepdim=True))).mean(-1).mean())
        grids.append(canonical(b, direction))

    block = pipe.transformer.transformer_blocks[12 if flux else 8]
    handles = [
        pipe.transformer.register_forward_pre_hook(check_input, with_kwargs=True),
        block.attn.register_forward_pre_hook(capture, with_kwargs=True)
    ]
    try:
        final = pipe(**arguments).images
    finally:
        for handle in handles:
            handle.remove()
    assert len(observations) == spec["steps"]
    trace = torch.stack(observations).cpu().numpy()
    grid = torch.stack(grids).cpu().numpy()
    assert np.isfinite(trace).all() and np.isfinite(grid).all()
    sigma = pipe.scheduler.sigmas.cpu().numpy()
    if len(sigma) != len(trace) + 1 or not np.all(np.diff(sigma) < 0):
        raise ValueError("Invalid noise schedule")
    decode(pipe, model, final).save(destination / "final.png")
    np.savez_compressed(destination / "trace.npz", score=trace, grid=grid, sigma=sigma)
