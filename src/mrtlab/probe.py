"""Synthetic GPU smoke probe, not a medical model benchmark."""
def probe():
    import json
    import tempfile
    from pathlib import Path
    import numpy as np
    import onnx
    from onnx import helper, TensorProto
    import onnxruntime as ort

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    c = helper.make_tensor("c", TensorProto.FLOAT, [1, 2], [1., 2.])
    graph = helper.make_graph([helper.make_node("Add", ["x", "c"], ["y"], name="probe_add")],
                              "synthetic", [x], [y], [c])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    providers = ort.get_available_providers()
    inputs = {"x": np.array([[3., 4.]], dtype=np.float32)}
    cpu = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    expected = cpu.run(None, inputs)[0]
    result = {"available_providers": providers, "cpu_ok": bool(np.allclose(expected, [[4., 6.]])),
              "dml": "not_available", "gpu_node_observed": False}
    if "DmlExecutionProvider" not in providers:
        return result
    try:
        with tempfile.TemporaryDirectory() as temp:
            opts = ort.SessionOptions()
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.enable_profiling = True
            opts.profile_file_prefix = str(Path(temp) / "probe")
            session = ort.InferenceSession(model.SerializeToString(), sess_options=opts,
                                           providers=["DmlExecutionProvider", "CPUExecutionProvider"])
            actual = session.run(None, inputs)[0]
            filename = session.end_profiling()
            events = json.loads(Path(filename).read_text(encoding="utf-8"))
            result["gpu_node_observed"] = any(
                event.get("args", {}).get("provider") == "DmlExecutionProvider" for event in events)
            result["dml"] = "numeric_match" if np.allclose(expected, actual) else "numeric_mismatch"
            del session
    except Exception as exc:
        result["dml"] = "failed"
        result["error_type"] = type(exc).__name__
    return result
