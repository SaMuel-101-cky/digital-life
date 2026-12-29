"""Keep Whisper windows, MuseTalk conditioning and portrait latents on one device."""
import torch
import logging


class MouthModel:
    """Capture only fixed shapes at startup. Serialize replay through the one GPU worker."""
    def __init__(self, model):
        self.vae, self.unet, self.pe, self.steps, _ = model
        self.graphs = {}

    def forward(self, latent, audio):
        result = self.unet.model(latent, self.steps, encoder_hidden_states=self.pe(audio))
        pixels = self.vae.vae.decode((1 / self.vae.scaling_factor) * result.sample).sample
        rgb = (pixels / 2 + 0.5).clamp(0, 1).float().mul_(255).round_().byte()
        return rgb.permute(0, 2, 3, 1).flip(-1).contiguous()

    @torch.inference_mode()
    def capture(self, batch):
        device = self.unet.device
        dtype = self.unet.model.dtype
        latent = torch.ones((batch, 8, 32, 32), device=device, dtype=dtype)
        audio = torch.ones((batch, 50, 384), device=device, dtype=dtype)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward(latent, audio)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.forward(latent, audio)
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graphs[batch] = graph, latent, audio, output

    def run(self, latent, audio):
        if len(latent) not in self.graphs:
            out = self.forward(latent, audio).cpu().numpy()
        else:
            graph, x, y, output = self.graphs[len(latent)]
            x.copy_(latent)
            y.copy_(audio)
            graph.replay()
            out = output.cpu().numpy()
        # Guard against rare FP16 SD-VAE washout batches by re-running affected frames eagerly once.
        if out.size and float(out.std()) < 15.0:
            logging.warning("MuseTalk low-variance FP16 batch detected (std=%.2f); retrying eagerly", float(out.std()))
            out = self.forward(latent, audio).cpu().numpy()
        return out


def prepare_model(model, batch, use_graph):
    runner = MouthModel(model)
    if use_graph and torch.cuda.is_available():
        for size in sorted({min(2, batch), batch}):
            try:
                runner.capture(size)
            except RuntimeError:
                logging.exception("CUDA Graph unavailable for batch %d, using eager execution", size)
    model[-1].mouth_model = runner


def windows(states, count, left):
    # LiveTalking uses [-2, +3) video frames at 50 Hz, with edge padding.
    centers = 2 * torch.arange(count, device=states.device) + left
    indices = centers[:, None] + torch.arange(-4, 6, device=states.device)
    return states[indices.clamp_(0, len(states) - 1)].reshape(count, -1, states.shape[-1])


class MuseBatches:
    def __init__(self, avatar):
        self.avatar = avatar
        self.device = avatar.unet.device
        self.dtype = avatar.unet.model.dtype
        self.latents = torch.cat(avatar.input_latent_list_cycle).to(self.device, self.dtype)
        self.runner = avatar.audio_processor.mouth_model

    def encode(self, samples, count, left):
        processor = self.avatar.audio_processor
        inputs = processor.feature_extractor(samples, return_tensors="pt", sampling_rate=16000)
        features = inputs.input_features.to(self.device, self.dtype)
        states = processor.whisper.encoder(features, output_hidden_states=True).hidden_states
        # Only the leading portion of Whisper's padded 30 s output is consumed.
        used = left + 2 * count + 4
        stacked = torch.stack([s[0, :used] for s in states], dim=1)
        return windows(stacked, count, left)

    def predict(self, chunks, positions, index):
        from utils.image import mirror_index
        ids = [mirror_index(len(self.latents), index + i) for i in positions]
        return self.runner.run(self.latents[ids], chunks[positions])

    def predict_indices(self, chunks, positions, frame_ids):
        return self.runner.run(self.latents[frame_ids], chunks[positions])
