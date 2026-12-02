* Added :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.overflow_action` to report MJWarp capacity overflows
  outside ``NewtonCfg.debug_mode`` (``"warn"``) or stop the run at the first overflow (``"raise"``), and
  :meth:`~isaaclab_newton.physics.MJWarpSolver.peak_usage` with the largest constraint-row and contact counts seen.
