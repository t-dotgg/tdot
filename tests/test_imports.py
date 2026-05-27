def test_package_imports():
    import selective_inference_sim

    assert selective_inference_sim.__all__ == [
        "data",
        "experiments",
        "protocols",
        "selectors",
        "testing",
    ]
