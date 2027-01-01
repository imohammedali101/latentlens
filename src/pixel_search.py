"""Raw-pixel baseline: the search features are the flattened image."""


def features(images):
    return images.flatten(1)
