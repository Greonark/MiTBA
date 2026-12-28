import torch


def make_natural_missing_cf_images(images, valid_hw):
    """
    Match Food101 natural image-missing representation:
    ones inside each original transformed image,
    zeros outside it after batch collation.
    """
    if not isinstance(images, (list, tuple)):
        raise RuntimeError("CF images must be list or tuple")

    if not isinstance(valid_hw, (list, tuple)):
        raise RuntimeError("Missing valid_hw metadata")

    output = []

    for view_idx, image_view in enumerate(images):
        if not torch.is_tensor(image_view) or image_view.ndim != 4:
            raise RuntimeError("Invalid CF image tensor")

        batch_size, channels, height, width = image_view.shape

        if len(valid_hw) != batch_size:
            raise RuntimeError("CF metadata batch size mismatch")

        cf_view = torch.zeros_like(image_view)

        for batch_idx, sample_hw in enumerate(valid_hw):
            if len(sample_hw) != len(images):
                raise RuntimeError("CF view count mismatch")

            h, w = sample_hw[view_idx]
            h, w = int(h), int(w)

            if not (0 < h <= height and 0 < w <= width):
                raise RuntimeError(
                    "Invalid original image dimensions"
                )

            cf_view[batch_idx, :, :h, :w] = 1

        output.append(cf_view)

    return output
