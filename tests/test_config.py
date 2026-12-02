import copy,json,tempfile,unittest
from pathlib import Path
from all_app.configuration import CORES,MODEL_TYPES,ROOT,WORKERS,load,source_type,stream_for

class ConfigTests(unittest.TestCase):
    def check(self,cfg):
        with tempfile.NamedTemporaryFile(mode='w',suffix='.json') as f:
            json.dump(cfg,f);f.flush();return load(f.name)

    def original(self):
        return json.loads((ROOT/'config.json').read_text())

    def camera_config(self):
        cfg = self.original()
        for stream, device in zip(cfg['streams'], ['/dev/video1', '/dev/video3']):
            stream.update(type='camera', source=device)
        return cfg

    def test_default_file_streams_have_three_models_and_fixed_cores(self):
        cfg=load('config.json')
        self.assertEqual(len(WORKERS),6)
        self.assertEqual([s['name'] for s in cfg['streams']],['camera','camera2'])
        self.assertEqual([s['type'] for s in cfg['streams']],['file','file'])
        for name,(cores,threads) in CORES.items():
            self.assertEqual(cfg[name]['ep_affinity'],cores)
            self.assertEqual(cfg[name]['intra_threads'],threads)
            self.assertEqual(stream_for(cfg,name)['source'],str(ROOT/'demo/customer-demo.mp4'))
            if MODEL_TYPES[name]=='mediapi':self.assertEqual(cfg[name]['max_hands'],2)
            else:self.assertTrue(Path(cfg[name]['model']).is_file())
        for camera in ['camera','camera2']:
            self.assertEqual({MODEL_TYPES[name] for name,route in cfg['routes'].items() if route==camera},{'yolov8n','yolov8s','mediapi'})
        self.assertEqual(cfg['display']['preview_width'],640)
        self.assertEqual(set(cfg['display']['positions']),set(WORKERS))

    def test_every_group_rejects_core_migration(self):
        for name in WORKERS:
            cfg=self.original();cfg[name]['ep_affinity']='8' if name!='yolov8n' else '12'
            with self.subTest(worker=name),self.assertRaises(ValueError):self.check(cfg)
        cfg=self.original();cfg['yolov8n']['intra_threads']=True
        with self.assertRaises(ValueError):self.check(cfg)

    def test_both_mediapipes_keep_two_hands(self):
        for name in ['mediapi','mediapi_2']:
            cfg=self.original();cfg[name]['max_hands']=1
            with self.assertRaises(ValueError):self.check(cfg)

    def test_each_model_requires_its_own_configuration(self):
        cfg=self.original();cfg.pop('mediapi_2')
        with self.assertRaises(ValueError):self.check(cfg)

    def test_stable_camera_paths_and_inference(self):
        cfg=self.original();cfg['streams'][1]['source']='/dev/v4l/by-id/usb-test-video-index0';cfg['streams'][1].pop('type')
        loaded=self.check(cfg)
        self.assertEqual(stream_for(loaded,'yolov8n_2')['type'],'camera')
        self.assertEqual(source_type('clip.mp4'),'file')

    def test_rejects_cross_camera_routing_and_missing_worker(self):
        for name in WORKERS:
            cfg=self.original();cfg['routes'][name]='camera' if name.endswith('_2') else 'camera2'
            with self.subTest(worker=name),self.assertRaises(ValueError):self.check(cfg)
        cfg=self.original();cfg['routes'].pop('yolov8n_2')
        with self.assertRaises(ValueError):self.check(cfg)

    def test_rejects_duplicate_camera_or_stream_name(self):
        for field,value in [('source','/dev/video1'),('name','camera')]:
            cfg=self.camera_config();cfg['streams'][1][field]=value
            with self.assertRaises(ValueError):self.check(cfg)

    def test_duplicate_device_alias_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'capture';target.touch()
            from unittest.mock import patch
            original_resolve=Path.resolve
            def resolve(path,*args,**kwargs):
                if str(path) in ['/dev/video1','/dev/v4l/by-id/alias']:return target
                return original_resolve(path,*args,**kwargs)
            cfg=self.camera_config();cfg['streams'][1]['source']='/dev/v4l/by-id/alias'
            with patch.object(Path,'resolve',resolve),self.assertRaises(ValueError):self.check(cfg)

    def test_rejects_insufficient_capture_rate(self):
        for index in [0,1]:
            cfg=self.original();cfg['streams'][index]['fps']=15
            with self.assertRaises(ValueError):self.check(cfg)

    def test_second_group_models_resolve_and_are_required(self):
        for name in ['yolov8n_2','yolov8s_2']:
            cfg=self.original();cfg[name]['model']='models/missing.onnx'
            with self.assertRaises(ValueError):self.check(cfg)
        loaded=load('config.json')
        for name in ['mediapi','mediapi_2']:
            with self.subTest(worker=name):
                model_dir=Path(loaded[name]['models'])
                self.assertEqual(model_dir,ROOT/'models/hand')
                for filename in ['hand_detector.onnx','hand_landmarks_detector.onnx',
                                 'hand_landmarks_detector_batch2.onnx']:
                    self.assertTrue((model_dir/filename).is_file())
            cfg=self.original();cfg[name]['models']='models/missing'
            with self.subTest(worker=name,missing=True),self.assertRaises(ValueError):self.check(cfg)

    def test_rejects_old_three_worker_config(self):
        cfg=self.original()
        for name in ['yolov8n_2','yolov8s_2','mediapi_2']:cfg.pop(name);cfg['routes'].pop(name)
        with self.assertRaises(ValueError):self.check(cfg)

    def test_rejects_synchronized_contract(self):
        cfg=self.original();cfg['pipeline']['mode']='sync'
        with self.assertRaises(ValueError):self.check(cfg)

if __name__=='__main__':unittest.main()
