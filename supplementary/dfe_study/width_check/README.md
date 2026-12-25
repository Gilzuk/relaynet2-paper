# Hidden width, step size and training diversity

Exploratory checks for Supplementary Section S30. PROTOCOL.md was committed before the runs, its amendments before theirs.

    cp -r ../transfer200 WORKDIR && (cd WORKDIR && bash reproduce.sh build)
    python section_x.py WORKDIR
    for c in echo 5 20 70; do python width_online.py WORKDIR $c; done
    python diversity.py WORKDIR        # needs AVX-512, like small_test.py
    python tuned_echo.py WORKDIR
    python tuned_hall.py WORKDIR

    python archived_kernel_check.py WORKDIR   # original kernel against the streaming archive

`logs/` holds the output of the committed runs.
