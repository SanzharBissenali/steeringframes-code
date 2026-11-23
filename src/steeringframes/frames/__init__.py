"""Model-independent machinery for training steering picture frames.

    canvas     ring mask, photo -> interior, frame + photo -> canvas, 8-bit conversion
    init       starting frames rendered from photographs of real picture frames (9-slice)
    eot        random input transforms of robust training and their differentiable surrogate
    defenses   the real (evaluation-time) JPEG, Gaussian-noise and Gaussian-blur defenses
    objective  the parallel / perpendicular loss terms and their normalizers
    pgd        projected sign gradient descent: step-size schedule, update, projection, batch sampling
    calibrate  the gradient-norm ratio that sets lambda
    train      the training loop (uses a model adapter, see ``steeringframes.interfaces``)
    targets    oracle targets
"""
