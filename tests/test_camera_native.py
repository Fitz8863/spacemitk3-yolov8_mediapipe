"""Exercise real GStreamer appsrc/appsink frame rejection without camera hardware."""
from pathlib import Path
import shlex,shutil,subprocess,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1]
PACKAGES=['opencv4','gstreamer-1.0','gstreamer-video-1.0','gstreamer-app-1.0']
AVAILABLE=bool(shutil.which('g++') and shutil.which('pkg-config') and
               subprocess.run(['pkg-config','--exists',*PACKAGES],capture_output=True).returncode==0)

@unittest.skipUnless(AVAILABLE,'native GStreamer/OpenCV development files unavailable')
class NativeCameraTests(unittest.TestCase):
    def test_bad_frame_flags_and_timeout(self):
        flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs',*PACKAGES],text=True))
        with tempfile.TemporaryDirectory() as directory:
            executable=Path(directory)/'camera_frames'
            subprocess.run(['g++','-O2','-std=c++17','-ffunction-sections','-fdata-sections',
                            str(ROOT/'cpp_app/tests/camera_frames.cpp'),*flags,'-lpthread',
                            '-Wl,--gc-sections','-o',str(executable)],check=True,capture_output=True,timeout=60)
            result=subprocess.run([str(executable)],check=True,capture_output=True,text=True,timeout=10)
            self.assertIn('PASS: corrupted/decode-only/gap frames rejected',result.stdout)

if __name__=='__main__':unittest.main()
