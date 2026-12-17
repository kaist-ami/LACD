# Adapted from our DINOv2_mmseg ViT-B/14 Cityscapes linear-probe experiment.
# One config for both initializations. See README.md for release changes.
dataset_type = 'CityscapesDataset'
data_root = 'data/cityscapes'
crop_size = (518, 518)
stride = (crop_size[0] // 2, crop_size[1] // 2)
data_preprocessor = dict(
    bgr_to_rgb=True,
    mean=[123.675, 116.28, 103.53,],
    pad_val=0,
    seg_pad_val=255,
    size=crop_size,
    std=[58.395, 57.12, 57.375,],
    type='SegDataPreProcessor')
default_hooks = dict(
    checkpoint=dict(by_epoch=True, interval=20, max_keep_ckpts=1, type='CheckpointHook'),
    logger=dict(interval=1, log_metric_by_epoch=True, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='SegVisualizationHook', draw=False, interval=100))
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=True)
norm_cfg = dict(requires_grad=True, type='SyncBN')
train_cfg = dict(by_epoch=True, max_epochs=300, val_interval=20)
optimizer = dict(lr=0.01, momentum=0.9, type='SGD', weight_decay=0.0005)
optim_wrapper = dict(
    clip_grad=None,
    optimizer=optimizer,
    type='OptimWrapper')
param_scheduler = [
    dict(
        begin=0,
        by_epoch=True,
        end=train_cfg['max_epochs'],
        eta_min=0.0001,
        power=0.9,
        type='PolyLR'),
]
resume = False
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(2048, 1024),
         ratio_range=(0.25, 1.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]
train_dataloader = dict(
    batch_size=128,
    dataset=dict(
        data_prefix=dict(
            img_path='leftImg8bit/train', seg_map_path='gtFine/train'),
        data_root=data_root,
        pipeline=train_pipeline,
        type=dataset_type),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='DefaultSampler'))
test_cfg = dict(type='TestLoop')
test_evaluator = dict(iou_metrics=['mIoU',], type='IoUMetric')
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(2048, 1024), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]
test_dataloader = dict(
    batch_size=8,
    dataset=dict(
        type=dataset_type,
        data_prefix=dict(
            img_path='leftImg8bit/val', seg_map_path='gtFine/val'),
        data_root=data_root,
        pipeline=test_pipeline),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_cfg = dict(type='ValLoop')
val_evaluator = dict(iou_metrics=['mIoU',], type='IoUMetric')
val_dataloader = test_dataloader
model = dict(
    type='EncoderDecoder',
    backbone=dict(type='FrozenViTB14', checkpoint=None, baseline=False),
    decode_head=dict(
        type='LastBlockBNHead',
        in_channels=[768],
        in_index=[3],
        input_transform='resize_concat',
        channels=768,
        dropout_ratio=0,
        num_classes=21,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    train_cfg=dict(),
    test_cfg=dict(mode='slide', crop_size=crop_size, stride=stride),
    data_preprocessor=data_preprocessor)
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=vis_backends)
