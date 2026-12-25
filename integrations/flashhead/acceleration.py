"""Apply the upstream Wan VAE layout and decoder flags after portrait setup."""


def apply_layout(vae):
    import torch
    from flash_head.wan.modules.vae import CausalConv3d
    torch.nn.utils.convert_conv3d_weight_memory_format(vae, torch.channels_last_3d)
    for layer in vae.modules():
        if isinstance(layer, CausalConv3d):
            p = layer._padding
            layer.padding = (0, p[2], p[0])
            layer._padding = (0, 0, 0, 0, p[4], p[5])
            layer.channels_last = True



def enable_decoder(vae):
    from flash_head.wan.modules.vae import CausalConv3d, Resample
    for layer in vae.decoder.modules():
        if isinstance(layer, CausalConv3d):
            layer.fp16_accum = (layer.kernel_size == (3, 3, 3) and layer.padding == (0, 1, 1)
                                and layer.stride == layer.dilation == (1, 1, 1)
                                and layer.groups == 1 and layer.in_channels == layer.out_channels
                                and layer.in_channels >= 96)
        elif isinstance(layer, Resample) and layer.mode in ("upsample2d", "upsample3d"):
            layer.fp16_accum = True
