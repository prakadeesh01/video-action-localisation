# =============================================================================
# ViViT Model Wrapper
# =============================================================================
# This module provides a wrapper for the ViViT (Video Vision Transformer)
# video classification model from Hugging Face Transformers. It loads a
# pre‑trained checkpoint (default: fine‑tuned on Kinetics‑400) and adapts
# the classification head to output the required number of classes (e.g., 25
# for HMDB_simp). The wrapper is compatible with the unified trainer
# (training.trainer.Trainer).
#
# A factory function `build_vivit` is provided for multi‑seed robustness

# =============================================================================

import torch.nn as nn
from transformers import AutoModelForVideoClassification


class ViViT(nn.Module):
    """
    Wrapper for the ViViT video classification model.

    The model loads a pre-trained checkpoint (default: ViViT-base fine-tuned
    on Kinetics-400) and replaces the classifier head to match the target number
    of classes. Optional dropout can be added before the final linear layer.
    The classifier attribute name may vary across Hugging Face versions; this
    wrapper checks for both 'classifier' and 'fc' to be robust.

    Attributes:
        model: The underlying Hugging Face AutoModelForVideoClassification instance.
    """

    def __init__(
        self,
        num_classes: int,
        model_name: str = "google/vivit-b-16x2-kinetics400",
        dropout: float = 0.0,
    ) -> None:
        """
        Initialise the ViViT model.

        Args:
            num_classes: Number of output classes (e.g., 25 for HMDB_simp).
            model_name : Hugging Face model identifier (default is the base
                         ViViT pre-trained on Kinetics-400).
            dropout    : Dropout probability applied before the final linear layer
                         (if > 0). 
        """
        super().__init__(ViViT, self).__init__()
        print(f"[INFO] Loading ViViT: {model_name}")

        # Load the pre‑trained model, automatically resizing the classifier head
        self.model = AutoModelForVideoClassification.from_pretrained(
            model_name,
            num_labels=num_classes,          # adapt head to num_classes
            ignore_mismatched_sizes=True,    # required because the original head had 400 classes
        )

        # Optionally insert an extra dropout layer before the classifier head
        # The classifier may be named 'classifier' or 'fc' depending on the model version.
        if dropout > 0.0:
            if hasattr(self.model, 'classifier'):
                in_features = self.model.classifier.in_features
                self.model.classifier = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(in_features, num_classes),
                )
                print(f"[INFO] Added dropout {dropout} to 'classifier' head")
            elif hasattr(self.model, 'fc'):
                in_features = self.model.fc.in_features
                self.model.fc = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(in_features, num_classes),
                )
                print(f"[INFO] Added dropout {dropout} to 'fc' head")
            else:
                # Fallback: warn that no suitable classifier attribute was found
                print("[WARNING] Could not locate classifier head ('classifier' or 'fc') - dropout not applied")

        print(f"[INFO] Model ready for {num_classes} classes")

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the ViViT model.

        Args:
            pixel_values: Input tensor of shape (batch_size, num_frames, channels, height, width).

        Returns:
            Model output (usually an object with a `.logits` attribute).
        """
        return self.model(pixel_values=pixel_values)


# -----------------------------------------------------------------------------
# Factory function for multi‑seed evaluation (used in `multi_seed_evaluation`)
# -----------------------------------------------------------------------------
def build_vivit(num_classes: int) -> ViViT:
    """
    Factory function that returns a fresh ViViT instance.

    This function is used by the statistical robustness check
    (multi_seed_evaluation in evaluation/metrics.py) to create a new model
    for each random seed, ensuring that each run starts from the same
    pre‑trained weights but with different random initialisations of the head
    (if any random layers are added).

    Args:
        num_classes: Number of output classes.

    Returns:
        ViViT: A new instance of the model.
    """
    return ViViT(num_classes=num_classes)