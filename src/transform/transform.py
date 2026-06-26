from PIL.Image import Image
import torchvision.transforms as T


class LeJEPATransform:
    num_global_views: int = 2
    num_local_views: int = 8

    def __init__(self):
        normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        color_jitter = T.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
        )

        self.global_transform = T.Compose(
            [
                T.RandomResizedCrop(
                    224, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC
                ),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomApply([color_jitter], p=0.8),
                T.RandomGrayscale(p=0.2),
                T.ToTensor(),
                normalize,
            ]
        )

        self.local_transform = T.Compose(
            [
                T.RandomResizedCrop(
                    96, scale=(0.05, 0.4), interpolation=T.InterpolationMode.BICUBIC
                ),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomApply([color_jitter], p=0.8),
                T.RandomGrayscale(p=0.2),
                T.ToTensor(),
                normalize,
            ]
        )

    def __call__(self, image: Image):
        if image.mode != "RGB":
            image = image.convert("RGB")

        views = [self.global_transform(image) for _ in range(self.num_global_views)]
        views.extend([self.local_transform(image) for _ in range(self.num_local_views)])

        return views
