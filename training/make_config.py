import yaml, sys
name, steps = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
f = lambda d, s, p, t, tr: dict(features_dir=d, sampling_weight=s, penalty_weight=p, truth=t, truncation_strategy=tr, type="mmap")
c = dict(window_step_ms=10, train_dir=f"trained/{name}", batch_size=128, clip_duration_ms=1500, eval_step_interval=500,
    features=[f("features/pos", 2., 1., True, "truncate_start"), *([f("features/poscmd", 1.5, 1., True, "truncate_start"), f("features/hard2", 5., 1.5, False, "truncate_start"), f("features/libri2", 6., 1., False, "random")] if name == "v3" else []), f("features/neg", 4., 1., False, "truncate_start"), f("neg/speech", 10., 1., False, "random"),
              *([f("features/hard", 5., 1.5, False, "truncate_start"), f("features/libri", 8., 1., False, "random")] if name != "v1" else []),
              f("neg/dinner_party", 10., 1., False, "random"), f("neg/no_speech", 5., 1., False, "random"), f("neg/dinner_party_eval", 0., 1., False, "split")],
    training_steps=steps, positive_class_weight=[1] * len(steps), negative_class_weight=([20] * 3 if name == "v1" else [20, 30, 40])[:len(steps)], learning_rates=[.001, .0003, .0001][:len(steps)],
    time_mask_max_size=[5] * len(steps), time_mask_count=[1] * len(steps), freq_mask_max_size=[3] * len(steps), freq_mask_count=[1] * len(steps),
    target_minimization=.9, minimization_metric=None, maximization_metric="average_viable_recall")
yaml.dump(c, open(f"{name}.yaml", "w"))
