"""Automatic natural portrait retouching and editable Photoshop exports."""
import io as byte_io
import json
import os
import pathlib
import numpy as np
import torch
from PIL import Image, ImageOps, ImageCms

import folder_paths
import comfy.model_management
from comfy.model_patcher import ModelPatcher
from comfy_api.latest import ComfyExtension, io
from .engine import RetouchModels, analyse, apply_subject_balance, finish_portrait, retouch, subject_balance
from .exporter import export_bundle, srgb_profile

folder_paths.add_model_folder_path('portrait', os.path.join(folder_paths.models_dir, 'portrait'))
PortraitModels = io.Custom('STUDIO_PORTRAIT_MODELS')
PortraitResult = io.Custom('STUDIO_PORTRAIT_RESULT')


class StudioPortraitLoad(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = folder_paths.filter_files_content_types(os.listdir(folder_paths.get_input_directory()), ['image'])
        return io.Schema(node_id='StudioPortraitLoad', display_name='Upload Portrait — Colour Managed 4K', category='Studio / Natural Portrait',
                         description='Normalize image orientation and convert an embedded colour profile to sRGB. Resize once to at most 3840 px. JPEG/PNG and standard 8-bit RGB image input; export does not create detail absent from the source.',
                         inputs=[io.Combo.Input('image', options=sorted(names), upload=io.UploadType.image),
                                 io.Int.Input('long_edge', default=3840, min=512, max=8192, step=16)],
                         outputs=[io.Image.Output('reference'), io.String.Output('metadata')])

    @classmethod
    def execute(cls, image, long_edge):
        path = folder_paths.get_annotated_filepath(image)
        if not folder_paths.exists_annotated_filepath(image):
            raise ValueError('The selected portrait is not in the ComfyUI input folder.')
        if not pathlib.Path(path).resolve().is_relative_to(pathlib.Path(folder_paths.get_input_directory()).resolve()):
            raise ValueError('Portrait input must stay inside the ComfyUI input folder.')
        with Image.open(path) as source:
            info = dict(source.info)
            rgb = ImageOps.exif_transpose(source).convert('RGB')
            profile = info.get('icc_profile')
            if profile:
                rgb = ImageCms.profileToProfile(rgb, ImageCms.ImageCmsProfile(byte_io.BytesIO(profile)), ImageCms.createProfile('sRGB'), outputMode='RGB')
            width, height = rgb.size
            if max(rgb.size) > long_edge:
                scale = long_edge/max(rgb.size)
                rgb = rgb.resize((round(width*scale), round(height*scale)), Image.Resampling.LANCZOS)
            array = np.asarray(rgb).astype(np.float32)/255
        metadata = {'source_name': pathlib.Path(image).name, 'source_dimensions': [width, height],
                    'input_profile': 'embedded profile converted to sRGB' if profile else 'missing profile; assumed sRGB',
                    'source_precision': '8-bit RGB decoding; 16-bit export does not recover missing source precision'}
        return io.NodeOutput(torch.from_numpy(array[None]), json.dumps(metadata))


class StudioPortraitModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='StudioPortraitModelLoader', display_name='Load Local Portrait Models', category='Studio / Natural Portrait',
                         description='Loads pinned local weights only. Run the installer/model downloader first; no inference-time network access.',
                         inputs=[], outputs=[PortraitModels.Output('models')])

    @classmethod
    def execute(cls):
        paths = {name: folder_paths.get_full_path_or_raise('portrait', name) for name in ['skin_blend.pt', 'skin_heal.pth', 'face_landmarker.task', 'skin_segmentation.tflite']}
        module = RetouchModels(paths['skin_blend.pt'], paths['skin_heal.pth'])
        patcher = ModelPatcher(module, load_device=comfy.model_management.get_torch_device(), offload_device=comfy.model_management.unet_offload_device())
        return io.NodeOutput({'patcher': patcher, 'paths': paths})


class StudioPortraitRetouch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='StudioPortraitRetouch', display_name='Automatic Natural Skin Retouch', category='Studio / Natural Portrait',
                         description='AI skin/feature masks, learned blemish healing and restrained tonal correction. Preserves pixels outside facial skin support. No face reshaping, blanket whitening, or whole-face diffusion. Candidate marks may include freckles/moles; inspect masks for important portraits.',
                         inputs=[io.Image.Input('reference'), PortraitModels.Input('models'), io.String.Input('metadata'),
                                 io.Combo.Input('mode', options=['fast', 'quality'], default='quality'),
                                 io.Float.Input('healing_strength', default=0.5, min=0, max=1, step=0.05),
                                 io.Float.Input('tone_strength', default=0.3, min=0, max=1, step=0.05),
                                 io.Float.Input('blemish_threshold', default=0.7, min=0.4, max=0.95, step=0.05),
                                 io.Boolean.Input('portrait_finish', default=False, optional=True)],
                         outputs=[PortraitResult.Output('result'), io.Image.Output('retouched'), io.Mask.Output('skin_mask')])

    @classmethod
    def execute(cls, reference, models, metadata, mode, healing_strength, tone_strength, blemish_threshold, portrait_finish=False):
        if reference.shape[0] != 1:
            raise ValueError('Use one photo per portrait job; batch automation queues one job per image.')
        photo = reference[0].detach().float().cpu().numpy().copy()
        faces, protected = analyse(photo, models['paths']['face_landmarker.task'], models['paths']['skin_segmentation.tflite'], mode == 'quality')
        comfy.model_management.load_models_gpu([models['patcher']])
        result = retouch(photo, models['patcher'].model, faces, protected, mode == 'quality', healing_strength, tone_strength, blemish_threshold)
        if portrait_finish:
            finish_portrait(result, faces)
        result['report'].update(mode=mode, healing_strength=healing_strength, tone_strength=tone_strength, blemish_threshold=blemish_threshold,
                                analysis_device='CPU / MediaPipe', retouch_device=str(next(models['patcher'].model.parameters()).device),
                                learned_models='ModelScope skin-retouching-torch / pinned 1df799569f7bcfcd0c93cd9d44cc960a893ae380')
        result['metadata'] = json.loads(metadata)
        return io.NodeOutput(result, torch.from_numpy(result['final'][None]), torch.from_numpy(result['tone_mask'][None]))


class StudioPortraitExport(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='StudioPortraitExport', display_name='Export PSD + TIFF + PNG + Audit', category='Studio / Natural Portrait',
                         description='Writes a colour-managed 16-bit raster-layer PSD, 16-bit TIFF, PNG preview/reference, masks and audit JSON. Validates file reopening before publishing the bundle. Photoshop remains optional.',
                         inputs=[PortraitResult.Input('result'), io.String.Input('filename_prefix', default='PORTRAIT/quality')],
                         outputs=[io.String.Output('report')], is_output_node=True)

    @classmethod
    def execute(cls, result, filename_prefix):
        root = pathlib.Path(folder_paths.get_output_directory())
        destination, report = export_bundle(result, root, filename_prefix, result['metadata'])
        subfolder = str(destination.relative_to(root.resolve())).replace(os.sep, '/')
        images = [{'filename': 'retouched.png', 'subfolder': subfolder, 'type': 'output'}]
        files = [{'filename': name, 'subfolder': subfolder, 'type': 'output'} for name in ['retouched.psd', 'retouched.tiff', 'report.json', 'original.png', 'skin_mask.png', 'blemish_mask.png', 'protected_mask.png']]
        return io.NodeOutput(json.dumps(report), ui={'images': images, 'files': files})


class StudioPortraitSubjectBalance(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='StudioPortraitSubjectBalance', display_name='Balance from Portrait Subject',
                         category='Studio / Natural Portrait', inputs=[io.Image.Input('image')],
                         outputs=[io.Image.Output()])

    @classmethod
    def execute(cls, image):
        landmark = folder_paths.get_full_path_or_raise('portrait', 'face_landmarker.task')
        segmentation = folder_paths.get_full_path_or_raise('portrait', 'skin_segmentation.tflite')
        balanced = []
        for frame in image.detach().float().cpu().numpy():
            faces, _ = analyse(frame, landmark, segmentation, False)
            if faces:
                face = max(faces, key=lambda value: np.count_nonzero(value['alpha'] > .75))
                l, t, r, b = face['box']
                exposure, gains = subject_balance(frame[t:b, l:r], face['alpha'])
                frame = apply_subject_balance(frame, exposure, gains)
            balanced.append(frame)
        return io.NodeOutput(torch.from_numpy(np.stack(balanced)))


class StudioPortraitExtension(ComfyExtension):
    async def get_node_list(self):
        return [StudioPortraitLoad, StudioPortraitModelLoader, StudioPortraitRetouch, StudioPortraitExport,
                StudioPortraitSubjectBalance]


async def comfy_entrypoint():
    return StudioPortraitExtension()
