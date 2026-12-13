"""Use the native LivePortrait warping and SPADE modules behind JoyVASA."""
import importlib
from importlib.util import module_from_spec, spec_from_file_location
import sys

import torch
import yaml


class TorchWarpingSpade:
    def __init__(self, checkout):
        self.device = torch.device("cuda", torch.cuda.current_device())
        package = "_digital_life_liveportrait_modules"
        directory = checkout / "src/modules"
        spec = spec_from_file_location(package, directory / "__init__.py",
                                       submodule_search_locations=[str(directory)])
        module = module_from_spec(spec)
        sys.modules[package] = module
        spec.loader.exec_module(module)
        warping = importlib.import_module(f"{package}.warping_network").WarpingNetwork
        spade = importlib.import_module(f"{package}.spade_generator").SPADEDecoder
        with (checkout / "src/config/models.yaml").open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)["model_params"]
        base = checkout / "pretrained_weights/liveportrait/base_models"
        self.warping = warping(**config["warping_module_params"])
        self.spade = spade(**config["spade_generator_params"])
        for model, name in ((self.warping, "warping_module"), (self.spade, "spade_generator")):
            model.load_state_dict(torch.load(base / f"{name}.pth", map_location="cpu", weights_only=True))
            model.eval().to(self.device)

    @torch.inference_mode()
    def predict(self, features, source_keypoints, driving_keypoints):
        features, source, driving = (
            torch.as_tensor(value, device=self.device, dtype=torch.float32)
            for value in (features, source_keypoints, driving_keypoints)
        )
        with torch.autocast("cuda", dtype=torch.float16):
            warped = self.warping(features, kp_source=source, kp_driving=driving)["out"]
            rgb = self.spade(warped)
        return rgb[0].permute(1, 2, 0).float().clamp(0, 1) * 255
