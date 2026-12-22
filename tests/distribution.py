"""Exercise the distribution script on a tiny synthetic prefix with no HIP."""
import hashlib
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest


class Distribution(unittest.TestCase):
    def test_package(self):
        package = Path(__file__).resolve().parents[1]/"runtime"/"package.sh"
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            prefix = out/"install"
            for name in ("bin","include","lib","share/radeoncptc/__pycache__"):
                (prefix/name).mkdir(parents=True)
            cli = prefix/"bin"/"radeoncptc"
            cli.write_text('#!/bin/sh\ntest "$*" = "doctor --cpu"\n')
            cli.chmod(0o755)
            for name in ("model.rad","calib.safetensors","transient.pyc","__pycache__/file"):
                (prefix/"share"/"radeoncptc"/name).write_bytes(b"excluded")
            def pack(path):
                result = subprocess.run(["bash",package,prefix,path],capture_output=True)
                return result.returncode
            first,second = out/"one.tar.gz",out/"two.tar.gz"
            self.assertEqual(pack(first),0)
            cli.touch()
            self.assertEqual(pack(second),0)
            self.assertEqual(first.read_bytes(),second.read_bytes())
            checksum = (out/"one.tar.gz.sha256").read_text().split()[0]
            self.assertEqual(hashlib.sha256(first.read_bytes()).hexdigest(),checksum)
            with tarfile.open(first) as archive:
                files = [f for f in archive if f.isfile()]
                self.assertEqual([f.name for f in files],["bin/radeoncptc"])
                self.assertTrue(files[0].mode & 0o111)
            self.assertNotEqual(pack(first),0)
            self.assertNotEqual(pack(prefix/"inside.tar.gz"),0)
            self.assertEqual(first.read_bytes(),second.read_bytes())


if __name__ == "__main__":
    unittest.main()
