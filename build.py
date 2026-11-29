#!/usr/bin/python3
import os
import glob
import shutil
import subprocess
import argparse


def run_command(command, env=None, capture=True):
    cmd = command if isinstance(command, list) else [p for p in command.split(" ") if p]
    try:
        if capture:
            out = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        else:
            subprocess.run(cmd, env=env, check=True)
            return [], []
    except subprocess.CalledProcessError as err:
        stdout_s = err.stdout.decode("UTF-8") if err.stdout else ""
        stderr_s = err.stderr.decode("UTF-8") if err.stderr else ""
        print("Err({})\n***stdout({})\n***stderr({})".format(err, stdout_s, stderr_s))
        raise err

    def get_non_empty_lines(s):
        return [t.strip() for t in s.decode("UTF-8").split("\n") if t.strip() != ""]
    return get_non_empty_lines(out.stdout), get_non_empty_lines(out.stderr)


def get_presets(cmake_dir):
    presets, _ = run_command("cmake {} --list-presets".format(cmake_dir))
    return [l.split('"')[1] for l in presets if '"' in l]


def run_cmake(cmake_dir, preset):
    run_command("cmake {} --preset={}".format(cmake_dir, preset))


def get_build_dir(cmake_dir, preset):
    base = preset
    for suffix in ("-train", "-opti"):
        if base.endswith(suffix) and "-pgo" in base:
            base = base[: -len(suffix)]
            break
    return os.path.join(cmake_dir, f"cmake-build-{base}")


def find_llvm_profdata(build_dir):
    cache_path = os.path.join(build_dir, "CMakeCache.txt")
    if os.path.isfile(cache_path):
        with open(cache_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("CMAKE_CXX_COMPILER:"):
                    compiler_dir = os.path.dirname(line.split("=", 1)[1].strip())
                    for rel in ("llvm-profdata", os.path.join("compiler", "llvm-profdata")):
                        candidate = os.path.join(compiler_dir, rel)
                        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                            return candidate
                    break
    return shutil.which("llvm-profdata-23") or shutil.which("llvm-profdata")


def merge_pgo_profiles(build_dir):
    pgo_dir = os.path.join(build_dir, "pgo-data")
    profraws = sorted(glob.glob(os.path.join(pgo_dir, "*.profraw")))
    if not profraws:
        return
    llvm_profdata = find_llvm_profdata(build_dir)
    profdata = os.path.join(pgo_dir, "default.profdata")
    run_command([llvm_profdata, "merge", f"-output={profdata}", *profraws], capture=False)


def build(cmake_dir, preset):
    build_dir = get_build_dir(cmake_dir, preset)
    run_command(["cmake", "--build", build_dir, "-j"])


def test(cmake_dir, preset, prof_dir=None):
    build_dir = get_build_dir(cmake_dir, preset)
    if prof_dir is not None:
        if os.path.exists(prof_dir):
            shutil.rmtree(prof_dir)
        os.makedirs(prof_dir, exist_ok=True)
        bins = sorted(glob.glob(os.path.join(build_dir, "bin", "*Tests")))
        for b in bins:
            env = os.environ.copy()
            env["LLVM_PROFILE_FILE"] = os.path.join(prof_dir, f"{os.path.basename(b)}.profraw")
            run_command([b], env=env, capture=False)
        return
    n_cpus = os.cpu_count()
    run_command(["ctest", "--test-dir", build_dir, "-j", str(n_cpus), "--output-on-failure"])


def run_gcc_coverage(cmake_dir, preset, extra_args):
    build_dir = get_build_dir(cmake_dir, preset)
    cov_dir = os.path.join(build_dir, "Coverage")
    os.makedirs(cov_dir, exist_ok=True)

    obj_dir = next((os.path.join(build_dir, d) for d in ("test", "UnitTests") if os.path.isdir(os.path.join(build_dir, d))), build_dir)
    cmd = [
        "gcovr",
        "--root",
        cmake_dir,
        obj_dir,
        "--exclude",
        "test/",
        "--exclude",
        "UnitTests/",
        "--exclude",
        "cmake-build-.*",
        "--exclude",
        "cmake/",
        "--exclude",
        "submodules/",
        "--exclude",
        "Simd/",
        "--exclude",
        "Profiler/",
        "--exclude",
        "NpyCpp/",
        "--exclude",
        "Performance/",
        "--exclude",
        "Eigen/",
        "--exclude-unreachable-branches",
        "--exclude-throw-branches",
        "--exclude-lines-by-pattern",
        r".*=\s*default\s*;",
        "--gcov-ignore-errors=source_not_found",
        "--print-summary",
        "--html-details",
        os.path.join(cov_dir, "coverage.html"),
    ]
    if extra_args:
        cmd.extend([a for a in extra_args.split(" ") if a])
    run_command(cmd, capture=False)


def run_clang_coverage(cmake_dir, preset, extra_args):
    build_dir = get_build_dir(cmake_dir, preset)
    cov_dir = os.path.join(build_dir, "Coverage")
    prof_dir = os.path.join(build_dir, "profraw")
    os.makedirs(cov_dir, exist_ok=True)

    bins = sorted(glob.glob(os.path.join(build_dir, "bin", "*Tests")))
    if not bins:
        return
    profraws = sorted(glob.glob(os.path.join(prof_dir, "*.profraw")))
    if not profraws:
        profraws = sorted(glob.glob(os.path.join(build_dir, "*.profraw")))
    profdata = os.path.join(cov_dir, "coverage.profdata")

    llvm_profdata = find_llvm_profdata(build_dir)
    llvm_cov = shutil.which("llvm-cov-23") or shutil.which("llvm-cov")
    run_command([llvm_profdata, "merge", "-sparse", *profraws, "-o", profdata], capture=False)

    obj_args = [bins[0]]
    for b in bins[1:]:
        obj_args.extend(["-object", b])

    ignore_re = "--ignore-filename-regex=(test/|UnitTests/|cmake-build-|cmake/|submodules/|Simd/|Profiler/|NpyCpp/|Performance/|Eigen/)"
    run_command([llvm_cov, "show", "-format=html", f"-output-dir={cov_dir}", f"-instr-profile={profdata}", *obj_args, ignore_re], capture=False)
    report_cmd = [llvm_cov, "report", f"-instr-profile={profdata}", *obj_args, ignore_re]
    if extra_args:
        report_cmd.extend([a for a in extra_args.split(" ") if a])
    run_command(report_cmd, capture=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", "-dir", "-d", type=str, required=True, help="cmake directory to build")
    parser.add_argument("--debug", "-debug", "-dbg", type=int, help="debug level (0-9)", default=0)
    parser.add_argument("--filter", "-filter", "-f", type=str, help="preset filter", default="")
    parser.add_argument("--ignore", "-ignore", "-i", type=str, help="preset ignore", default="")
    parser.add_argument("--gcovr_extra_args", "-gcovr_extra_args", "-g", type=str, help="extra arguments to pass to gcovr", default="")
    args = parser.parse_args()

    presets = get_presets(args.dir)
    for preset in presets:
        if args.filter != "" and args.filter not in preset:
            continue
        if args.ignore != "" and args.ignore in preset:
            continue

        if args.debug > 0:
            print("running preset {} ...".format(preset))

        if args.debug > 1:
            print("\t[{}] running cmake...".format(preset))
        run_cmake(args.dir, preset)
        if args.debug > 1:
            print("\t[{}] ... cmake done!".format(preset))

        if args.debug > 1:
            print("\t[{}] building...".format(preset))
        build(args.dir, preset)
        if args.debug > 1:
            print("\t[{}] ... build done!".format(preset))

        if args.debug > 1:
            print("\t[{}] testing...".format(preset))
        build_dir = get_build_dir(args.dir, preset)
        prof_dir = os.path.join(build_dir, "profraw") if preset == "clang-coverage" else None
        test(args.dir, preset, prof_dir=prof_dir)
        if args.debug > 1:
            print("\t[{}] ... testing done!".format(preset))

        if "-pgo" in preset and preset.endswith("-train") and not preset.startswith("gcc-"):
            if args.debug > 1:
                print("\t[{}] merging PGO profiles...".format(preset))
            merge_pgo_profiles(build_dir)
            if args.debug > 1:
                print("\t[{}] ... PGO merge done!".format(preset))

        if preset == "gcc-coverage":
            if args.debug > 1:
                print("\t[{}] running gcovr...".format(preset))
            run_gcc_coverage(args.dir, preset, args.gcovr_extra_args)
            if args.debug > 1:
                print("\t[{}] ... gcovr done!".format(preset))

        if preset == "clang-coverage":
            if args.debug > 1:
                print("\t[{}] running llvm-cov...".format(preset))
            run_clang_coverage(args.dir, preset, None)
            if args.debug > 1:
                print("\t[{}] ... llvm-cov done!".format(preset))

        if args.debug > 0:
            print("... done!")


if __name__ == "__main__":
    main()
