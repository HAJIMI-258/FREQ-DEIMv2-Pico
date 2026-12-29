"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 D-FINE authors. All Rights Reserved.
"""

import torch
import torch.utils.data as data
import torch.nn.functional as F
from torch.utils.data import default_collate

import torchvision
import torchvision.transforms.v2 as VT
from torchvision.transforms.v2 import functional as VF, InterpolationMode

import math
import random
from functools import partial

from ..core import register
torchvision.disable_beta_transforms_warning()
from copy import deepcopy
from PIL import Image, ImageDraw
import os
from collections import defaultdict, deque


__all__ = [
    'DataLoader',
    'BaseCollateFunction',
    'BatchImageCollateFunction',
    'batch_image_collate_fn'
]


@register()
class DataLoader(data.DataLoader):
    __inject__ = ['dataset', 'collate_fn']

    def __init__(self, dataset, batch_size=1, num_workers=0, drop_last=False,
                 collate_fn=None, shuffle=False, pin_memory=False, persistent_workers=False):
        super().__init__(dataset, batch_size=batch_size, num_workers=num_workers,
                         drop_last=drop_last, collate_fn=collate_fn, shuffle=shuffle,
                         pin_memory=pin_memory, persistent_workers=persistent_workers)

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + "("
        for n in ['dataset', 'batch_size', 'num_workers', 'drop_last', 'collate_fn']:
            format_string += "\n"
            format_string += "    {0}: {1}".format(n, getattr(self, n))
        format_string += "\n)"
        return format_string

    def set_epoch(self, epoch):
        self._epoch = epoch
        self.dataset.set_epoch(epoch)
        self.collate_fn.set_epoch(epoch)

    @property
    def epoch(self):
        return self._epoch if hasattr(self, '_epoch') else -1

    @property
    def shuffle(self):
        return self._shuffle

    @shuffle.setter
    def shuffle(self, shuffle):
        assert isinstance(shuffle, bool), 'shuffle must be a boolean'
        self._shuffle = shuffle


@register()
def batch_image_collate_fn(items):
    """only batch image
    """
    return torch.cat([x[0][None] for x in items], dim=0), [x[1] for x in items]


class BaseCollateFunction(object):
    def set_epoch(self, epoch):
        if not hasattr(self, "_shared_epoch"):
            self._shared_epoch = torch.tensor(-1, dtype=torch.int64).share_memory_()
        self._shared_epoch.fill_(epoch)

    @property
    def epoch(self):
        return self._shared_epoch.item() if hasattr(self, "_shared_epoch") else -1

    def __call__(self, items):
        raise NotImplementedError('')


def generate_scales(base_size, base_size_repeat):
    scale_repeat = (base_size - int(base_size * 0.75 / 32) * 32) // 32
    scales = [int(base_size * 0.75 / 32) * 32 + i * 32 for i in range(scale_repeat)]
    scales += [base_size] * base_size_repeat
    scales += [int(base_size * 1.25 / 32) * 32 - i * 32 for i in range(scale_repeat)]
    return scales


def _cxcywh_to_xyxy(boxes):
    if boxes.numel() == 0:
        return boxes.reshape(-1, 4)
    centers, sizes = boxes[..., :2], boxes[..., 2:]
    return torch.cat((centers - sizes / 2, centers + sizes / 2), dim=-1)


def _xyxy_to_cxcywh(boxes):
    if boxes.numel() == 0:
        return boxes.reshape(-1, 4)
    top_left, bottom_right = boxes[..., :2], boxes[..., 2:]
    return torch.cat(((top_left + bottom_right) / 2, bottom_right - top_left), dim=-1)


def detection_cutmix(images, targets, patch, donor_shift=1, min_visible=0.25):
    """Apply box-aware CutMix to an already resized detection batch.

    Destination objects whose centers are replaced are removed. Donor objects
    whose centers fall inside the pasted patch are clipped to the patch and kept
    only when at least ``min_visible`` of their box remains. This keeps box/image
    supervision synchronized and supports empty-label negative images.
    """
    if images.ndim != 4:
        raise ValueError(f"images must have shape [B,C,H,W], got {tuple(images.shape)}")
    if len(images) != len(targets):
        raise ValueError("images and targets must have equal batch length")
    if len(images) < 2:
        return images, targets
    if not 0.0 <= min_visible <= 1.0:
        raise ValueError("min_visible must be in [0, 1]")

    image_height, image_width = images.shape[-2:]
    x1, y1, x2, y2 = map(int, patch)
    x1, x2 = sorted((max(0, min(image_width, x1)), max(0, min(image_width, x2))))
    y1, y2 = sorted((max(0, min(image_height, y1)), max(0, min(image_height, y2))))
    if x1 == x2 or y1 == y2:
        return images, targets

    donor_targets = targets[-donor_shift:] + targets[:-donor_shift]
    updated_images = images.clone()
    updated_images[:, :, y1:y2, x1:x2] = images[:, :, y1:y2, x1:x2].roll(
        shifts=donor_shift, dims=0
    )

    patch_box = images.new_tensor(
        [x1 / image_width, y1 / image_height, x2 / image_width, y2 / image_height]
    )
    updated_targets = []
    for destination, donor in zip(targets, donor_targets):
        destination = deepcopy(destination)
        destination_boxes = destination['boxes']
        donor_boxes = donor['boxes']
        destination_xyxy = _cxcywh_to_xyxy(destination_boxes)
        donor_xyxy = _cxcywh_to_xyxy(donor_boxes)

        if len(destination_boxes):
            destination_area = (
                (destination_xyxy[:, 2] - destination_xyxy[:, 0]).clamp(min=0)
                * (destination_xyxy[:, 3] - destination_xyxy[:, 1]).clamp(min=0)
            )
            destination_overlap = (
                (
                    torch.minimum(destination_xyxy[:, 2], patch_box[2])
                    - torch.maximum(destination_xyxy[:, 0], patch_box[0])
                ).clamp(min=0)
                * (
                    torch.minimum(destination_xyxy[:, 3], patch_box[3])
                    - torch.maximum(destination_xyxy[:, 1], patch_box[1])
                ).clamp(min=0)
            )
            destination_visibility = 1.0 - (
                destination_overlap / destination_area.clamp(min=1e-12)
            )
            destination_visibility = destination_visibility.clamp(0.0, 1.0)
            centers = destination_boxes[:, :2]
            destination_inside = (
                (centers[:, 0] >= patch_box[0])
                & (centers[:, 0] < patch_box[2])
                & (centers[:, 1] >= patch_box[1])
                & (centers[:, 1] < patch_box[3])
            )
            destination_keep = ~destination_inside
        else:
            destination_keep = torch.zeros(0, dtype=torch.bool, device=images.device)
            destination_visibility = images.new_zeros((0,))

        if len(donor_boxes):
            donor_centers = donor_boxes[:, :2]
            donor_inside = (
                (donor_centers[:, 0] >= patch_box[0])
                & (donor_centers[:, 0] < patch_box[2])
                & (donor_centers[:, 1] >= patch_box[1])
                & (donor_centers[:, 1] < patch_box[3])
            )
            clipped = donor_xyxy.clone()
            clipped[:, 0] = clipped[:, 0].clamp(min=patch_box[0], max=patch_box[2])
            clipped[:, 1] = clipped[:, 1].clamp(min=patch_box[1], max=patch_box[3])
            clipped[:, 2] = clipped[:, 2].clamp(min=patch_box[0], max=patch_box[2])
            clipped[:, 3] = clipped[:, 3].clamp(min=patch_box[1], max=patch_box[3])
            original_area = (
                (donor_xyxy[:, 2] - donor_xyxy[:, 0]).clamp(min=0)
                * (donor_xyxy[:, 3] - donor_xyxy[:, 1]).clamp(min=0)
            )
            clipped_area = (
                (clipped[:, 2] - clipped[:, 0]).clamp(min=0)
                * (clipped[:, 3] - clipped[:, 1]).clamp(min=0)
            )
            visible_ratio = clipped_area / original_area.clamp(min=1e-12)
            donor_keep = donor_inside & (visible_ratio >= min_visible) & (clipped_area > 0)
            donor_clipped_boxes = _xyxy_to_cxcywh(clipped[donor_keep])
        else:
            donor_keep = torch.zeros(0, dtype=torch.bool, device=images.device)
            visible_ratio = images.new_zeros((0,))
            donor_clipped_boxes = donor_boxes.reshape(-1, 4)

        destination['boxes'] = torch.cat(
            (destination_boxes[destination_keep], donor_clipped_boxes), dim=0
        )
        destination['labels'] = torch.cat(
            (destination['labels'][destination_keep], donor['labels'][donor_keep]), dim=0
        )

        for key in ('area', 'iscrowd'):
            destination_value = destination.get(key)
            donor_value = donor.get(key)
            if (
                torch.is_tensor(destination_value)
                and torch.is_tensor(donor_value)
                and destination_value.ndim > 0
                and donor_value.ndim > 0
                and len(destination_value) == len(destination_boxes)
                and len(donor_value) == len(donor_boxes)
            ):
                pasted = donor_value[donor_keep]
                if key == 'area' and len(pasted):
                    pasted = pasted * visible_ratio[donor_keep].to(pasted.dtype)
                destination[key] = torch.cat(
                    (destination_value[destination_keep], pasted), dim=0
                )

        destination['cutmix'] = torch.cat(
            (
                torch.ones(int(destination_keep.sum().item()), device=images.device),
                visible_ratio[donor_keep].to(images.device),
            )
        )
        # `occlusion_visibility` is an exact training-only target for the
        # destination objects: the pasted rectangle is a known synthetic
        # occluder. Donor boxes are crop-truncated rather than occluded, so
        # they remain aligned but are excluded from the visibility loss.
        destination['occlusion_visibility'] = torch.cat(
            (
                destination_visibility[destination_keep].to(images.device),
                torch.ones(int(donor_keep.sum().item()), device=images.device),
            )
        )
        destination['occlusion_supervised'] = torch.cat(
            (
                torch.ones(
                    int(destination_keep.sum().item()),
                    dtype=torch.bool,
                    device=images.device,
                ),
                torch.zeros(
                    int(donor_keep.sum().item()),
                    dtype=torch.bool,
                    device=images.device,
                ),
            )
        )
        updated_targets.append(destination)

    return updated_images, updated_targets


@register()
class BatchImageCollateFunction(BaseCollateFunction):
    def __init__(
        self, 
        stop_epoch=None, 
        ema_restart_decay=0.9999,
        base_size=640,
        base_size_repeat=None,
        mixup_prob=0.0,
        mixup_epochs=[0, 0],
        cutmix_prob=0.0,
        cutmix_epochs=(0, 0),
        cutmix_alpha=1.0,
        cutmix_min_visible=0.25,
        copyblend_prob=0.0,
        copyblend_epochs=[0, 0],
        copyblend_type='blend',
        conflict_with_mixup=False,
        area_threshold=100,
        num_objects=3,
        with_expand=False,
        expand_ratios=[0.1, 0.25],
        random_num_objects=False,
        data_vis=False,
        vis_save='./vis_dataset/'
    ) -> None:
        super().__init__()
        self.base_size = base_size
        self.scales = generate_scales(base_size, base_size_repeat) if base_size_repeat is not None else None
        self.stop_epoch = stop_epoch if stop_epoch is not None else 100000000
        self.ema_restart_decay = ema_restart_decay
        self.mixup_prob, self.mixup_epochs = mixup_prob, mixup_epochs
        self.cutmix_prob, self.cutmix_epochs = cutmix_prob, cutmix_epochs
        self.cutmix_alpha = cutmix_alpha
        self.cutmix_min_visible = cutmix_min_visible
        if not 0.0 <= cutmix_prob <= 1.0 or cutmix_alpha <= 0.0:
            raise ValueError("CutMix requires a probability in [0, 1] and positive alpha")
        if not 0.0 <= cutmix_min_visible <= 1.0:
            raise ValueError("cutmix_min_visible must be in [0, 1]")
        if cutmix_prob:
            print(f"     ### Box-aware CutMix p={cutmix_prob}, epochs={cutmix_epochs} ###")

        self.copyblend_prob, self.copyblend_epochs, self.copyblend_type = copyblend_prob, copyblend_epochs, copyblend_type
        self.area_threshold, self.num_objects = area_threshold, num_objects
        self.data_vis, self.vis_save = data_vis, vis_save
        self.with_expand, self.expand_ratios, self.random_num_objects = with_expand, expand_ratios, random_num_objects
        self.conflict_with_mixup = conflict_with_mixup  # 是否冲突

        if self.mixup_prob > 0 or self.copyblend_prob > 0:
            if os.path.isdir(self.vis_save):
                for file in os.listdir(self.vis_save):
                    os.remove('{}/{}'.format(self.vis_save, file))
            os.makedirs(self.vis_save, exist_ok=True) if self.data_vis else None

            if self.mixup_prob > 0:
                print("     ### Using MixUp with Prob@{} in {} epochs ### ".format(mixup_prob, mixup_epochs))
            if self.copyblend_prob > 0:
                print("     ### Using CopyBlend-{} with Prob@{} in {} epochs ### ".format(copyblend_type, copyblend_prob, copyblend_epochs))
                print(f'     ### CopyBlend -- area threshold@{area_threshold} and num of object@{num_objects} ###     ')
                if self.with_expand:
                    print(f'     ### CopyBlend -- expand@{expand_ratios} ###     ')
                if self.random_num_objects:
                    print(f'     ### CopyBlend -- random num of objects@{[1, self.num_objects]} ###     ')

        if stop_epoch is not None:
            print("     ### Multi-scale Training until {} epochs ### ".format(self.stop_epoch))
            print("     ### Multi-scales@ {} ###        ".format(self.scales))
        self.print_info_flag = True
        self.print_copyblend_flag = True
        # self.interpolation = interpolation

    def apply_mixup(self, images, targets):
        """
        Applies Mixup augmentation to the batch if conditions are met.

        Args:
            images (torch.Tensor): Batch of images.
            targets (list[dict]): List of target dictionaries corresponding to images.

        Returns:
            tuple: Updated images and targets
        """
        # Log when Mixup is permanently disabled
        if self.epoch == self.mixup_epochs[-1] and self.print_info_flag:
            print(f"     ### Attention --- Mixup is closed after epoch@ {self.epoch} ###")
            self.print_info_flag = False

        MixUp_flag, CopyBlend_flag = False, False
        beta = round(random.uniform(0.45, 0.55), 6)
        if (
            self.cutmix_epochs[0] <= self.epoch < self.cutmix_epochs[-1]
            and random.random() < self.cutmix_prob
        ):
            lam = random.betavariate(self.cutmix_alpha, self.cutmix_alpha)
            cut_ratio = math.sqrt(1.0 - lam)
            image_height, image_width = images.shape[-2:]
            cut_width = max(1, round(image_width * cut_ratio))
            cut_height = max(1, round(image_height * cut_ratio))
            center_x = random.randrange(image_width)
            center_y = random.randrange(image_height)
            patch = (
                center_x - cut_width // 2,
                center_y - cut_height // 2,
                center_x + cut_width // 2,
                center_y + cut_height // 2,
            )
            return detection_cutmix(
                images,
                targets,
                patch,
                donor_shift=1,
                min_visible=self.cutmix_min_visible,
            )

        # Apply Mixup if within specified epoch range and probability threshold
        if random.random() < self.mixup_prob and self.mixup_epochs[0] <= self.epoch < self.mixup_epochs[-1]:
            # Generate mixup ratio
            beta = round(random.uniform(0.45, 0.55), 6)
            MixUp_flag = True

            # Mix images
            images = images.roll(shifts=1, dims=0).mul_(1.0 - beta).add_(images.mul(beta))

            # Prepare targets for Mixup
            shifted_targets = targets[-1:] + targets[:-1]
            updated_targets = deepcopy(targets)

            for i in range(len(targets)):
                # Combine boxes, labels, and areas from original and shifted targets
                updated_targets[i]['boxes'] = torch.cat([targets[i]['boxes'], shifted_targets[i]['boxes']], dim=0)
                updated_targets[i]['labels'] = torch.cat([targets[i]['labels'], shifted_targets[i]['labels']], dim=0)
                updated_targets[i]['area'] = torch.cat([targets[i]['area'], shifted_targets[i]['area']], dim=0)

                # Add mixup ratio to targets
                updated_targets[i]['mixup'] = torch.tensor(
                    [beta] * len(targets[i]['labels']) + [1.0 - beta] * len(shifted_targets[i]['labels']), 
                    dtype=torch.float32
                    )
            targets = updated_targets

        elif (self.copyblend_epochs[0] <= self.epoch < self.copyblend_epochs[-1] and random.random() < self.copyblend_prob):
            if self.epoch == self.copyblend_epochs[-1] and self.print_copyblend_flag:
                print(f"     ### Attention --- CopyBlend closed after epoch@ {self.epoch} ###")
                self.print_copyblend_flag = False

            CopyBlend_flag = True
            objects_pool = defaultdict(list)
            img_height, img_width = images[0].shape[-2:]

            # get all valid objects in batch
            for i in range(len(images)):
                source_boxes = targets[i]['boxes']
                source_labels = targets[i]['labels']
                source_areas = targets[i]['area']
                
                # filter valid objects
                valid_objects = [idx for idx in range(len(source_boxes)) if source_areas[idx] >= self.area_threshold]
                for idx in valid_objects:
                    objects_pool['boxes'].append(source_boxes[idx])
                    objects_pool['labels'].append(source_labels[idx])
                    objects_pool['areas'].append(source_areas[idx])
                    objects_pool['image_idx'].append(i)
                    objects_pool['image_height'].append(img_height)
                    objects_pool['image_width'].append(img_width)
            
            # check if objects_pool is empty
            if len(objects_pool['boxes']) == 0:
                return images, targets
            
            # convert list to tensor for convenient operation
            for key in ['boxes', 'labels', 'areas']:
                objects_pool[key] = torch.stack(objects_pool[key]) if objects_pool[key] else torch.tensor([])
                
            # apply CopyBlend
            batch_size = len(images)
            updated_images = images.clone()
            updated_targets = deepcopy(targets)

            for i in range(batch_size):
                # randomly decide the number of objects to blend
                if self.random_num_objects:
                    num_objects = random.randint(1, min(self.num_objects, len(objects_pool['boxes'])))
                else:
                    num_objects = min(self.num_objects, len(objects_pool['boxes']))
                
                # randomly select objects to blend
                selected_indices = random.sample(range(len(objects_pool['boxes'])), num_objects)
                
                blend_boxes = []
                blend_labels = []
                blend_areas = []
                blend_mixup_ratios = []

                for idx in selected_indices:
                    # get source object information
                    box = objects_pool['boxes'][idx]
                    label = objects_pool['labels'][idx]
                    area = objects_pool['areas'][idx]
                    source_idx = objects_pool['image_idx'][idx]
                    source_height = objects_pool['image_height'][idx]
                    source_width = objects_pool['image_width'][idx]
                    
                    # calculate source object size and position
                    cx, cy, w, h = box
                    x1_src, y1_src = int((cx - w / 2) * source_width), int((cy - h / 2) * source_height)
                    x2_src, y2_src = int((cx + w / 2) * source_width), int((cy + h / 2) * source_height)

                    # check if source object is out of bound
                    x1_src, y1_src = max(x1_src, 0), max(y1_src, 0)
                    x2_src, y2_src = min(x2_src, img_width), min(y2_src, img_height)
                    new_w_px, new_h_px = x2_src - x1_src, y2_src - y1_src
                    # check if source object is valid
                    if new_w_px <= 0 or new_h_px <= 0:
                        continue

                    # randomly determine blend position
                    x1 = random.randint(0, img_width - new_w_px) if new_w_px < img_width else 0
                    y1 = random.randint(0, img_height - new_h_px) if new_h_px < img_height else 0
                    # after the above limit, [x2, y2] will not be out of bound, so no need to check
                    x2, y2 = x1 + new_w_px, y1 + new_h_px
                    
                    # calculate new normalized coordinates
                    new_cx, new_cy = (x1 + new_w_px / 2) / img_width, (y1 + new_h_px / 2) / img_height
                    new_w, new_h = new_w_px / img_width, new_h_px / img_height

                    # add to blend list - use original unexpanded box
                    blend_boxes.append(torch.tensor([new_cx, new_cy, new_w, new_h]))
                    blend_labels.append(label)
                    blend_areas.append(area)
                    # mixup ratio
                    blend_mixup_ratios.append(1.0 - beta)

                    # handle expanded area
                    if self.with_expand:
                        alpha = round(random.uniform(self.expand_ratios[0], self.expand_ratios[1]), 6)
                        expand_w, expand_h = int(new_w_px * alpha), int(new_h_px * alpha)
                        # check if out of bound: get the best offset in GT image
                        x1_expand, y1_expand = x1_src - max(x1_src - expand_w, 0), y1_src - max(y1_src - expand_h, 0)
                        x2_expand, y2_expand = min(x2_src + expand_w, img_width) - x2_src, min(y2_src + expand_h, img_height) - y2_src
                        # check if out of bound: whether the expanded area is out of bound in blend image
                        new_x1_expand, new_y1_expand = x1 - max(x1 - x1_expand, 0), y1 - max(y1 - y1_expand, 0)
                        new_x2_expand, new_y2_expand = min(x2 + x2_expand, img_width) - x2, min(y2 + y2_expand, img_height) - y2
                        # update
                        x1_src, y1_src, x2_src, y2_src = x1_src - new_x1_expand, y1_src - new_y1_expand, x2_src + new_x2_expand, y2_src + new_y2_expand
                        x1, y1, x2, y2 = x1 - new_x1_expand, y1 - new_y1_expand, x2 + new_x2_expand, y2 + new_y2_expand

                    # blend original area first
                    copy_patch_orig = images[source_idx, :, y1_src:y2_src, x1_src:x2_src]
                    if self.copyblend_type == 'blend':
                        blended_patch = updated_images[i, :, y1:y2, x1:x2] * beta + copy_patch_orig * (1 - beta)
                        updated_images[i, :, y1:y2, x1:x2] = blended_patch
                    else:
                        updated_images[i, :, y1:y2, x1:x2] = copy_patch_orig
                    
                # add blended objects to targets
                if len(blend_boxes) > 0:
                    blend_boxes = torch.stack(blend_boxes)
                    blend_labels = torch.stack(blend_labels)
                    blend_areas = torch.stack(blend_areas)
                    
                    # add mixup ratio
                    updated_targets[i]['mixup'] = torch.tensor(
                        [1.0] * len(updated_targets[i]['boxes']) + blend_mixup_ratios, 
                        dtype=torch.float32
                    )
                    # update targets
                    updated_targets[i]['boxes'] = torch.cat([updated_targets[i]['boxes'], blend_boxes])
                    updated_targets[i]['labels'] = torch.cat([updated_targets[i]['labels'], blend_labels])
                    updated_targets[i]['area'] = torch.cat([updated_targets[i]['area'], blend_areas])

            images, targets = updated_images, updated_targets

            if self.data_vis and CopyBlend_flag:
                for i in range(len(updated_targets)):
                    image_tensor = images[i]
                    if image_tensor.min() < 0:  # use normalization
                        image_tensor = image_tensor * torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) \
                            + torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                    image_tensor_uint8 = (image_tensor * 255).type(torch.uint8)
                    image_numpy = image_tensor_uint8.numpy().transpose((1, 2, 0))
                    pilImage = Image.fromarray(image_numpy)
                    draw = ImageDraw.Draw(pilImage)
                    print('mix_vis:', i, 'boxes.len=', len(updated_targets[i]['boxes']))
                    for box in updated_targets[i]['boxes']:
                        draw.rectangle([int(box[0]*640 - (box[2]*640)/2), int(box[1]*640 - (box[3]*640)/2), 
                                        int(box[0]*640 + (box[2]*640)/2), int(box[1]*640 + (box[3]*640)/2)], outline=(255,255,0))
                    pilImage.save(self.vis_save + str(i) + "_"+ str(len(updated_targets[i]['boxes'])) +'_out.jpg')

        return images, targets

    def __call__(self, items):
        images = torch.cat([x[0][None] for x in items], dim=0)
        targets = [x[1] for x in items]

        # Mixup
        images, targets = self.apply_mixup(images, targets)

        if self.scales is not None and self.epoch < self.stop_epoch:
            # sz = random.choice(self.scales)
            # sz = [sz] if isinstance(sz, int) else list(sz)
            # VF.resize(inpt, sz, interpolation=self.interpolation)

            sz = random.choice(self.scales)
            images = F.interpolate(images, size=sz)
            if 'masks' in targets[0]:
                for tg in targets:
                    tg['masks'] = F.interpolate(tg['masks'], size=sz, mode='nearest')
                raise NotImplementedError('')

        return images, targets
