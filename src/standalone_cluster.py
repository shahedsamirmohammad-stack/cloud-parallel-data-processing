"""
Helper to run a Spark *standalone* cluster (1 master + N workers) on the
cloud VM that runs the Databricks notebook, and to submit jobs to it.

Why: Databricks Free Edition is serverless, so the number of workers cannot be
chosen there. To measure scalability with 1, 2, 4 and 8 workers we start our
own Spark standalone cluster (real Master and Worker JVM processes, one core
each) next to the notebook, and submit the same PySpark job to it.
"""
import glob
import re
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

VENV = os.environ.get("CP_VENV", "/tmp/cp_sparkenv")
PYSPARK_VERSION = os.environ.get("CP_PYSPARK_VERSION", "4.0.1")
WORK = os.environ.get("CP_WORK", "/tmp/cp_cluster")
MASTER_PORT, MASTER_UI = 7077, 8090
_procs = []


def sh(cmd, check=True, **kw):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed: {cmd}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def venv_python():
    return f"{VENV}/bin/python"


SPARK_ROOT = os.environ.get("CP_SPARK_ROOT", "/tmp/cp_spark")
ENV_CACHE = os.environ.get("CP_ENV_CACHE", "/Volumes/workspace/default/cloud_project/env")
_T0 = time.time()


def spark_home():
    """The Spark distribution that ships inside the PySpark source package."""
    return f"{SPARK_ROOT}/pyspark-{PYSPARK_VERSION}/pyspark"


def _log(msg):
    print(f"[cluster {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _tail(path, n=2000):
    try:
        with open(path, errors="replace") as f:
            return f.read()[-n:]
    except Exception:
        return ""


def _run(cmd, log, timeout):
    """Run a shell command with its output in a log file (not a pipe, so a child process that
    keeps running can never block us), and kill the whole process group on timeout."""
    with open(log, "a") as f:
        f.write(f"\n$ {cmd}\n")
        f.flush()
        p = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise RuntimeError(f"timed out after {timeout}s: {cmd}\n{_tail(log)}")
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): {cmd}\n{_tail(log)}")


def _env_ok():
    r = subprocess.run([venv_python(), "-c",
                        "import pyspark,py4j,numpy,pandas,pyarrow;print(pyspark.__version__)"],
                       capture_output=True, text=True, timeout=120)
    return r.returncode == 0 and r.stdout.strip() == PYSPARK_VERSION


def _download_spark(log):
    """Download the PySpark source package (it contains the full Spark distribution) and unpack it.
    pip would spend many minutes re-packing its 400 MB of jars, so we unpack it directly."""
    import urllib.request
    os.makedirs(SPARK_ROOT, exist_ok=True)
    name = f"pyspark-{PYSPARK_VERSION}.tar.gz"
    tgz, cache = f"{SPARK_ROOT}/{name}", f"{ENV_CACHE}/{name}"
    if os.path.exists(cache):
        _log(f"copying {name} from the cloud Volume cache")
        shutil.copy(cache, tgz)
    else:
        with urllib.request.urlopen(f"https://pypi.org/pypi/pyspark/{PYSPARK_VERSION}/json",
                                    timeout=60) as r:
            url = [u["url"] for u in json.loads(r.read())["urls"]
                   if u["packagetype"] == "sdist"][0]
        _log(f"downloading {name} from PyPI")
        with urllib.request.urlopen(url, timeout=120) as r, open(tgz, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        try:
            os.makedirs(ENV_CACHE, exist_ok=True)
            shutil.copy(tgz, cache)
            _log(f"cached {name} in the cloud Volume")
        except Exception as e:
            _log(f"could not cache {name}: {e}")
    _log("unpacking Spark")
    _run(f"tar -C {SPARK_ROOT} -xzf {tgz}", log, 900)
    os.remove(tgz)
    pkg = f"{SPARK_ROOT}/pyspark-{PYSPARK_VERSION}"
    for d in ("jars", "bin", "sbin", "data", "licenses"):   # same layout that setup.py installs
        if os.path.isdir(f"{pkg}/deps/{d}") and not os.path.exists(f"{pkg}/pyspark/{d}"):
            shutil.move(f"{pkg}/deps/{d}", f"{pkg}/pyspark/{d}")
    for f in glob.glob(f"{pkg}/pyspark/bin/*") + glob.glob(f"{pkg}/pyspark/sbin/*"):
        os.chmod(f, 0o755)


def ensure_env():
    """Prepare open-source Spark + an isolated Python venv for the workers (does not touch the
    notebook's own Spark). Takes about 1-2 minutes on a fresh serverless machine."""
    os.makedirs(f"{WORK}/logs", exist_ok=True)
    log = f"{WORK}/logs/setup.log"
    t = time.time()
    if not os.path.exists(f"{spark_home()}/jars"):
        _download_spark(log)
    if not (os.path.exists(venv_python()) and _env_ok()):
        _log("creating the Python environment")
        shutil.rmtree(VENV, ignore_errors=True)
        _run(f"{sys.executable} -m venv --without-pip {VENV}", log, 300)
        setup_py = open(f"{SPARK_ROOT}/pyspark-{PYSPARK_VERSION}/setup.py").read()
        m = re.search(r"py4j==([0-9.]+)", setup_py)
        py4j = f"py4j=={m.group(1)}" if m else "py4j"
        _run(f"{sys.executable} -m pip --python {venv_python()} install -q --progress-bar off "
             f"--disable-pip-version-check {py4j} numpy pandas pyarrow", log, 900)
        site = glob.glob(f"{VENV}/lib/python*/site-packages")[0]
        with open(f"{site}/cp_pyspark.pth", "w") as f:
            f.write(f"{SPARK_ROOT}/pyspark-{PYSPARK_VERSION}\n")
        if not _env_ok():
            raise RuntimeError("PySpark environment check failed\n" + _tail(log))
    java_home = os.environ.get("JAVA_HOME") or os.path.dirname(os.path.dirname(
        os.path.realpath(shutil.which("java"))))
    os.environ["JAVA_HOME"] = java_home
    _log(f"environment ready ({time.time() - t:.0f}s): Spark {PYSPARK_VERSION}, java {java_home}")
    return {"python": venv_python(), "spark_home": spark_home(), "java_home": java_home,
            "pyspark": PYSPARK_VERSION}


def _env():
    env = dict(os.environ)
    sh_home = spark_home()
    env.update({"SPARK_HOME": sh_home, "PYSPARK_PYTHON": venv_python(),
                "PYSPARK_DRIVER_PYTHON": venv_python(), "SPARK_LOCAL_IP": "127.0.0.1",
                "SPARK_LOCAL_DIRS": f"{WORK}/local", "SPARK_WORKER_DIR": f"{WORK}/workers",
                "SPARK_NO_DAEMONIZE": "1"})
    env.pop("SPARK_REMOTE", None)
    env.pop("SPARK_CONNECT_MODE_ENABLED", None)
    return env


def _wait_port(port, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        with socket.socket() as s:
            s.settimeout(2)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.5)
    raise TimeoutError(f"port {port} did not open")


def master_url():
    return f"spark://127.0.0.1:{MASTER_PORT}"


def alive_workers():
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{MASTER_UI}/json/", timeout=5) as r:
            st = json.loads(r.read())
        return [w for w in st.get("workers", []) if w.get("state") == "ALIVE"]
    except Exception:
        return []


def start_cluster(n_workers, cores_per_worker=1, worker_memory="1500m"):
    """Start 1 master and n worker JVMs. Each worker offers `cores_per_worker` cores."""
    stop_cluster()
    _log(f"starting 1 master + {n_workers} workers ({cores_per_worker} core, {worker_memory} each)")
    os.makedirs(f"{WORK}/logs", exist_ok=True)
    os.makedirs(f"{WORK}/local", exist_ok=True)
    env, cls = _env(), f"{spark_home()}/bin/spark-class"
    m_log = open(f"{WORK}/logs/master.log", "w")
    _procs.append(subprocess.Popen(
        [cls, "org.apache.spark.deploy.master.Master", "--host", "127.0.0.1",
         "--port", str(MASTER_PORT), "--webui-port", str(MASTER_UI)],
        env=env, stdout=m_log, stderr=subprocess.STDOUT, start_new_session=True))
    _wait_port(MASTER_PORT)
    for i in range(n_workers):
        w_log = open(f"{WORK}/logs/worker_{i}.log", "w")
        _procs.append(subprocess.Popen(
            [cls, "org.apache.spark.deploy.worker.Worker", master_url(),
             "--cores", str(cores_per_worker), "--memory", worker_memory,
             "--webui-port", str(8100 + i), "--work-dir", f"{WORK}/workers/w{i}"],
            env=env, stdout=w_log, stderr=subprocess.STDOUT, start_new_session=True))
    t = time.time()
    while len(alive_workers()) < n_workers:
        if time.time() - t > 120:
            raise TimeoutError(f"only {len(alive_workers())}/{n_workers} workers registered")
        time.sleep(1)
    _log(f"{len(alive_workers())} workers alive")
    return {"master": master_url(), "workers": len(alive_workers()),
            "cores_per_worker": cores_per_worker, "worker_memory": worker_memory}


def stop_cluster():
    for p in _procs:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except Exception:
            pass
    for p in _procs:
        try:
            p.wait(timeout=20)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
    _procs.clear()
    # also clean up anything left from an earlier notebook state
    subprocess.run("pkill -f 'org.apache.spark.deploy.(master.Master|worker.Worker)'",
                   shell=True, capture_output=True)
    time.sleep(1)


def submit(script, args, n_executors, executor_memory="1200m", driver_memory="1500m",
           timeout=3600):
    """spark-submit a PySpark script to the standalone cluster and return its metrics."""
    cmd = [f"{spark_home()}/bin/spark-submit", "--master", master_url(),
           "--deploy-mode", "client",
           "--driver-memory", driver_memory,
           "--executor-memory", executor_memory,
           "--executor-cores", "1",
           "--total-executor-cores", str(n_executors),
           "--conf", "spark.scheduler.minRegisteredResourcesRatio=1.0",
           "--conf", "spark.scheduler.maxRegisteredResourcesWaitingTime=120s",
           "--conf", f"spark.sql.shuffle.partitions={max(8, 4 * n_executors)}",
           "--conf", "spark.default.parallelism=" + str(max(8, 4 * n_executors)),
           "--conf", "spark.ui.enabled=false",
           "--conf", f"spark.local.dir={WORK}/local",
           script] + list(args)
    t = time.time()
    try:
        r = subprocess.run(cmd, env=_env(), capture_output=True, text=True, timeout=timeout)
        rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:   # keep whatever finished before the time limit
        rc = -9
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = (e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")) + \
              f"\nTIMEOUT after {timeout}s"
    wall = round(time.time() - t, 2)
    metrics, done = None, []
    for line in out.splitlines():
        if line.startswith("METRICS_JSON="):
            metrics = json.loads(line[len("METRICS_JSON="):])
        elif line.startswith("TASK_JSON="):
            done.append(json.loads(line[len("TASK_JSON="):]))
    if metrics is None and done:
        metrics = {"tasks": done, "partial": True}
    return {"returncode": rc, "wall_seconds": wall, "metrics": metrics,
            "stdout_tail": out[-3000:], "stderr_tail": err[-3000:]}
