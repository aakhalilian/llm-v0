"""
Learning-rate schedules: what learning rate to use at each step.

"constant": the M3 baseline. Same lr from the first step to the last.

"cosine": warmup, then cosine decay (the GPT-3 / Llama recipe).

    peak ┤      ╭──╮
         │     ╱    ╲_
         │    ╱       ╲_
         │   ╱           ╲__
     min ┤  ╱                ╲____
       0 ┼─┴──────────────────────── step
          warmup     cosine decay

  Warmup (linear, 0 -> peak): at the start, Adam's running averages m and v
  are built from very few gradients, so its step sizes are unreliable, and the
  random initial weights produce large, erratic gradients. Ramping up avoids
  taking full-size steps based on bad estimates.

  Cosine decay (peak -> min): early on, big steps make fast progress. Later,
  the loss landscape is explored and big steps just bounce around the bottom
  of the valley; smaller steps let the weights settle into it. The cosine
  shape stays near the peak for a while, then drops, then flattens out:

      lr = min + 0.5 * (peak - min) * (1 + cos(pi * progress)),  progress 0 -> 1
"""

import math


def lr_multiplier_at(step, total_steps, train_config):
    """
    The schedule as a factor between 0 and 1: lr = peak * factor.

    From milestone 5 on there can be two peaks (AdamW's learning_rate and
    Muon's muon_learning_rate), and both follow this same shape.
    """
    if train_config.lr_schedule == "constant":
        return 1.0

    if train_config.lr_schedule == "cosine":
        warmup = train_config.warmup_steps
        minimum = train_config.min_lr_ratio
        if step < warmup:
            # (step + 1) so the very first step isn't lr = 0, a wasted step.
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        progress = min(progress, 1.0)
        return minimum + 0.5 * (1 - minimum) * (1 + math.cos(math.pi * progress))

    raise ValueError(f"unknown lr_schedule {train_config.lr_schedule!r}")


def learning_rate_at(step, total_steps, train_config):
    """AdamW's learning rate at this step (the number train.py logs)."""
    return train_config.learning_rate * lr_multiplier_at(step, total_steps, train_config)
