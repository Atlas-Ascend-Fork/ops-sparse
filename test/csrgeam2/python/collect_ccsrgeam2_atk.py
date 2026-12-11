# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the task's official collector with ATK's documented custom-data callback switch."""
import argparse
import hashlib
import importlib.util
import json
import logging
import os
import shutil
from pathlib import Path
import sys


def load_collector(test_cases, overlay=None):
    # The supplied collect.py imports its sibling modules and records build_commands() in its manifest.
    source = test_cases / "performance" / "collect.py"
    spec = importlib.util.spec_from_file_location("ccsrgeam2_official_collector", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load official collector from {source}")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    build_commands = official.build_commands

    def with_custom_data(case_file, suite, backend):
        commands = build_commands(case_file, suite, backend)
        tasks = [command for command in commands if command[:4] == [sys.executable, "-m", "atk", "task"]]
        if len(tasks) != 1:
            raise RuntimeError("expected one official python -m atk task command")
        if overlay is not None:
            plugin = tasks[0].index("-p") + 1
            if Path(tasks[0][plugin]).resolve() != (test_cases / "atk").resolve():
                raise ValueError("unexpected official ATK plugin path")
            tasks[0][plugin] = str(overlay)
        if "--enable_custom_data" not in tasks[0]:
            tasks[0].append("--enable_custom_data")
        return commands

    official.build_commands = with_custom_data
    return official


def create_overlay(test_cases, output):
    if output.exists():
        raise FileExistsError(f"fresh collection directory required: {output}")
    original = test_cases / "atk" / "function_ccsrgeam2.py"
    helper = Path(__file__).with_name("ccsrgeam2_atk_lifecycle.py")
    overlay = output.with_name(output.name + ".callback")
    sources = overlay / "callback_sources"
    sources.mkdir(parents=True, exist_ok=False)
    digests = {}
    for source, name in ((original, "official.source"), (helper, "lifecycle.source")):
        data = source.read_bytes()
        (sources / name).write_bytes(data)
        digests[name] = hashlib.sha256(data).hexdigest()
    for file in original.parent.iterdir():
        if file != original and file.is_file() and file.suffix in (".py", ".yaml"):
            (overlay / file.name).symlink_to(file.resolve())
    # ATK scans the plugin source for @register and imports the class in that same
    # registered module. Preserve every original byte (including CRLF) before appending the hook.
    lifecycle_digest = digests.get("lifecycle.source")
    suffix = f"""
import hashlib as _cb_hashlib
import importlib.machinery as _cb_machinery
import importlib.util as _cb_util
import sys as _cb_sys
_cb_source = Path(__file__).resolve().parent / "callback_sources" / "lifecycle.source"
_cb_data = _cb_source.read_bytes()
if _cb_hashlib.sha256(_cb_data).hexdigest() != {lifecycle_digest!r}:
    raise ValueError("ATK lifecycle source SHA256 mismatch")
_cb_name = "_ccsrgeam2_atk_lifecycle_" + {lifecycle_digest!r}
_cb_loader = _cb_machinery.SourceFileLoader(_cb_name, str(_cb_source))
_cb_spec = _cb_util.spec_from_loader(_cb_name, _cb_loader)
_cb_module = _cb_util.module_from_spec(_cb_spec)
_cb_sys.modules[_cb_name] = _cb_module
_cb_loader.exec_module(_cb_module)
_cb_module.install(Ccsrgeam2)
"""
    loader = (sources / "official.source").read_bytes() + suffix.encode()
    (overlay / original.name).write_bytes(loader)
    digests[original.name] = hashlib.sha256(loader).hexdigest()
    digests["official_collect.py"] = hashlib.sha256(
        (test_cases / "performance" / "collect.py").read_bytes()
    ).hexdigest()
    (sources / "source_sha256.json").write_text(json.dumps(digests, sort_keys=True, indent=2) + "\n")
    return overlay, hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = os.getenv("CCSRGEAM2_TEST_CASES")
    project = (
        Path(default_dir)
        if default_dir
        else Path(__file__).resolve().parents[3] / "task_materials" / "aclsparseCcsrgeam2" / "test_cases"
    )
    parser.add_argument("--test-cases", type=Path, default=project,
                        help="directory containing the supplied performance/collect.py and atk/")
    parser.add_argument("--accuracy-output-callback", action="store_true",
                        help="call the original exporter when ATK accuracy returns the device output")
    parser.add_argument("--suite", choices=("performance", "memory"), required=True)
    parser.add_argument("--backend", choices=("npu", "gpu"), required=True)
    parser.add_argument("--case-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--trace-run", action="store_true")
    parser.add_argument("--kernel-csv")
    parser.add_argument("--raw-profile")
    parser.add_argument("--trace-metadata")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    args = parser.parse_args(argv)
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
    options = vars(args)
    materials = options.pop("test_cases").resolve(strict=True)
    if not options.pop("accuracy_output_callback"):
        logging.info("%s", load_collector(materials).collect(**options))
        return
    output = Path(options["output_dir"]).resolve()
    overlay, binding = create_overlay(materials, output)
    key = "CCSRGEAM2_ATK_CALLBACK_BINDING"
    old = os.environ.get(key)
    os.environ[key] = binding
    try:
        logging.info("%s", load_collector(materials, overlay).collect(**options))
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old
        if output.is_dir():
            archive = output / "atk_callback"
            shutil.copytree(overlay / "callback_sources", archive)
            shutil.copyfile(overlay / "function_ccsrgeam2.py", archive / "function_ccsrgeam2.py")


if __name__ == "__main__":
    main()
