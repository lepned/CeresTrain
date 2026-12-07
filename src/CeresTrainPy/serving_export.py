# License Notice

"""
This file is part of the CeresTrain project at https://github.com/dje-dev/CeresTrain.
Copyright (C) 2023- by David Elliott and the CeresTrain Authors.

Ceres is free software distributed under the terms of the GNU General Public License v3.0.
You should have received a copy of the GNU General Public License along with CeresTrain.
If not, see <http://www.gnu.org/licenses/>.
"""

# End of License Notice

"""Optional post-export hook: after a checkpoint's ONNX export, run a user-supplied command (for example a script that
turns the exported graph into the form a particular inference engine serves, and validates it).

Exec config keys (both optional; absent = no-op):
  ServingExportCommand         command line template; placeholders {onnx} (the exported .onnx), {ckpt} (the checkpoint
                               file), {id} (the config id), {outdir} (the run's output directory), {code} (this
                               source directory). Split with shlex; no shell.
  ServingExportTimeoutSeconds  wall-clock limit for the command (default 3600); on expiry its process group is killed.

The command runs in its own process group in the background (training never waits for it), on the rank that writes
the checkpoint only. stdout / stderr go to <onnx>.serving_export.log. A non-zero exit, a timeout or a launch failure
is printed as an ERROR line; training continues in every case."""

import os
import shlex
import signal
import subprocess
import threading
import time


def launch(config, onnx_path, ckpt_path, outputs_dir):
  cmd = getattr(config, 'Exec_ServingExportCommand', None)
  if not cmd:
    return None
  if not onnx_path or not os.path.isfile(onnx_path):
    print(f'ERROR: SERVING_EXPORT not started: no exported ONNX for this checkpoint ({onnx_path})', flush=True)
    return None
  timeout = int(getattr(config, 'Exec_ServingExportTimeoutSeconds', 3600) or 3600)
  fields = dict(onnx=onnx_path, ckpt=ckpt_path or '', id=getattr(config, 'Exec_ID', ''), outdir=outputs_dir,
                code=os.path.dirname(os.path.abspath(__file__)))
  try:
    argv = [a.format(**fields) for a in shlex.split(cmd)]
  except (KeyError, IndexError, ValueError) as e:
    print(f'ERROR: SERVING_EXPORT bad ServingExportCommand {cmd!r}: {type(e).__name__}: {e}', flush=True)
    return None
  log_path = onnx_path + '.serving_export.log'
  try:
    log = open(log_path, 'w')
    p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
  except Exception as e:
    print(f'ERROR: SERVING_EXPORT launch failed ({type(e).__name__}: {e}) for {argv}', flush=True)
    return None
  print(f'INFO: SERVING_EXPORT started pid {p.pid} (timeout {timeout} s, log {log_path}): {" ".join(argv)}', flush=True)

  def watch():
    t0 = time.time()
    try:
      rc = p.wait(timeout=timeout)
      level = 'INFO' if rc == 0 else 'ERROR'
      print(f'{level}: SERVING_EXPORT finished rc={rc} after {time.time() - t0:.0f} s ({os.path.basename(onnx_path)}; '
            f'log {log_path})', flush=True)
    except subprocess.TimeoutExpired:
      try:
        os.killpg(p.pid, signal.SIGKILL)
      except Exception:
        p.kill()
      p.wait()
      print(f'ERROR: SERVING_EXPORT timed out after {timeout} s and was killed ({os.path.basename(onnx_path)}; '
            f'log {log_path})', flush=True)
    finally:
      log.close()

  threading.Thread(target=watch, name='serving_export_watch', daemon=True).start()
  return p
