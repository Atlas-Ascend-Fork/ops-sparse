# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the unmodified task plugin's measurement method to its successful ATK output call."""
import json
import os
from pathlib import Path


def measure_scope(plugin):
    folder = os.environ.get("CCSRGEAM2_RECORD_DIR")
    if not folder or getattr(plugin, "operation", None) is None:
        return None
    strategy = plugin.task_result.case_config.strategy
    suite = strategy["profile"]
    if suite not in ("memory", "performance"):
        return None
    backend = "gpu" if plugin.device in ("cuda", "gpu") else plugin.device
    return Path(folder), backend, suite, strategy["case_index"]


def existing_measurement(plugin, claim, root, backend, suite, index):
    # Independent ATK invocations must not emit a second set of profiler markers.
    # Only reuse an already completed export of the same actual materialized input and index.
    from common.core import input_hash
    try:
        digest = (claim / "completed.sha256").read_text().strip()
    except FileNotFoundError as exc:
        raise RuntimeError(f"measurement already active or previously failed: {claim}") from exc
    if input_hash(plugin.values) != digest:
        raise ValueError(f"repeated ATK logical case has different input: {claim}")
    raw = json.loads((root / backend / (digest + ".json")).read_text())
    if ((raw["suite"], raw["backend"], raw["case_index"], raw["input_sha256"]) != (suite, backend, index, digest)
            or raw["custom_data"]["input_sha256"] != digest):
        raise ValueError(f"original measurement provenance differs: {claim}")
    return raw["custom_data"]


def install(plugin):
    initialize = plugin.init_by_input_data
    execute = plugin.__call__
    export = plugin.export_custom_data

    def initialize_sample(self, input_data):
        initialize(self, input_data)
        setattr(self, "_ccsr_atk_custom_data", None)
        setattr(self, "_ccsr_atk_failed", False)
        setattr(self, "_ccsr_atk_scope", None)

    def close_failed_measurement(self, exc):
        setattr(self, "_ccsr_atk_failed", True)
        try:
            self.close()
        except Exception as cleanup:
            exc.add_note(f"closing the native operation also failed: {cleanup!r}")

    def export_once(self, input_data):
        if getattr(self, "_ccsr_atk_failed", False):
            raise RuntimeError("previous ATK sample measurement failed")
        scope = measure_scope(self)
        if scope is None:
            return export(self, input_data)
        cached = getattr(self, "_ccsr_atk_custom_data", None)
        if cached is not None:
            if getattr(self, "_ccsr_atk_scope", None) != scope:
                raise RuntimeError("ATK logical case changed without initializing the new sample")
            return cached
        root, backend, suite, index = scope
        claims = root / "callback_claims" / backend
        claims.mkdir(parents=True, exist_ok=True)
        claim = claims / f"{suite}_{index:06d}"
        try:
            try:
                claim.mkdir()
            except FileExistsError:
                result = existing_measurement(self, claim, *scope)
            else:
                # This is the published exporter executing on the original live operation and ATK input.
                result = export(self, input_data)
                digest = result["input_sha256"]
                if not (root / backend / (digest + ".json")).is_file():
                    raise RuntimeError("official plugin returned without persisting its measurement")
                # Rename a complete digest atomically before another worker may use this result.
                marker = claim / "pending.sha256"
                marker.write_text(digest + "\n")
                marker.rename(claim / "completed.sha256")
            setattr(self, "_ccsr_atk_scope", scope)
            setattr(self, "_ccsr_atk_custom_data", result)
            return result
        except BaseException as exc:
            close_failed_measurement(self, exc)
            raise

    def complete_output(self, input_data, with_output=False):
        try:
            outputs = execute(self, input_data, with_output=with_output)
        except BaseException as exc:
            if measure_scope(self) is not None:
                close_failed_measurement(self, exc)
            raise
        if with_output and measure_scope(self) is not None:
            export_once(self, input_data)
        return outputs

    plugin.init_by_input_data = initialize_sample
    plugin.__call__ = complete_output
    plugin.export_custom_data = export_once
