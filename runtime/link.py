"""Link the pinned Apache-2.0 core and seven built-in modules into two ELF files.

Use the configured Ninja compile/link lines so the device ABI, export list,
stdlib and vendor dependencies stay identical to the reference build.
"""
import argparse
from pathlib import Path
import os
import shlex
import shutil
import subprocess

MODULES = ("libavx", "libgeneric", "libr4d", "libref", "libquant", "qwen4exp_fp8", "sealkv")
HERE = Path(__file__).resolve().parent


def run(*cmd):
    subprocess.run(cmd, check=True)


def commands(target):
    return subprocess.check_output(["ninja", "-t", "commands", target], text=True).splitlines()


def link_line(target):
    line = shlex.split(commands(target)[-1])
    if line[:2] != [":", "&&"] or line[-2:] != ["&&", ":"]:
        raise ValueError("unexpected Ninja rule for " + target)
    return line[2:-2]


def module(name):
    cmd = link_line(name)
    so = cmd[cmd.index("-o") + 1]
    obj = "rc_" + name + ".o"
    # Resolve each module internally before localizing shared GGML definitions. Only
    # its prefixed ABI functions enter the executable's built-in registry.
    run("ld", "-r", "-o", obj, *(s for s in cmd if s.endswith(".o")))
    exports = subprocess.check_output(["nm", "-D", "--defined-only", so], text=True)
    symbols = [s.split()[-1] for s in exports.splitlines()
               if s.split()[-1].startswith(("rad_", "r4d_ar_traffic_rank"))]
    if "rad_plugin_info" not in symbols:
        raise ValueError("missing module " + name)
    mapping = Path(obj + ".names")
    mapping.write_text("".join(f"{s} rc_{name}_{s}\n" for s in symbols))
    run("objcopy", "-w", "-L", "_ZN2lq4ggml*", "--redefine-syms=" + str(mapping), obj)
    return symbols


def registry(modules):
    decl, entries = [], []
    for name in modules:
        for symbol in module(name):
            func = f"rc_{name}_{symbol}"
            decl.append(f'extern "C" void {func}();')
            entries.append(f'    {{"{name}", "{symbol}", &{func}}},')
    code = (HERE / "registry.cpp.in").read_text()
    Path("registry.cpp").write_text(code.replace("@DECL@", "\n".join(decl))
                                   .replace("@ENTRIES@", "\n".join(entries)))
    run(os.environ.get("CXX", "g++-14"), "-std=c++20", "-O2", "-c", "registry.cpp")


def compile_unit(target, source):
    line, = (s for s in commands(target) if s.endswith("/" + source) and " -c " in s)
    cmd = shlex.split(line)
    path = Path(cmd[-1])
    code = path.read_text().replace("dlsym(", "rc_symbol(")
    if source == "oai.cpp":
        # Keep the documented -1 sentinel, reject other negatives and avoid
        # truncating an oversized positive limit into a negative int32.
        old = "if (mt_named && mt == 0)"
        if code.count(old) != 1:
            raise ValueError("unexpected completion parser")
        code = code.replace(old, "if (mt_named && (mt < -1 || mt == 0 || mt > INT32_MAX))")
        code = code.replace("must be >= 1, or -1 for no limit",
                            "must be in [1, 2147483647], or -1 for no limit")
    if source == "loader.cpp":
        start = code.index("    std::vector<std::string> files, stems;")
        end = code.index("    std::vector<Staged> staged;", start)
        code = (code[:start] + '    std::string where = "RadeonCPTC";\n'
                + '    const auto files = rc_files(dirs);\n' + code[end:])
        code = code.replace("dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)", "rc_module(path)")
        code = code.replace("dlclose(", "rc_release(")
    dest = Path(source)
    dest.write_text("// Modified by RadeonCPTC for static registration.\n" + code)
    cmd[-1:] = ["-I" + str(path.parent), "-include", str(HERE / "registry.hpp"), source]
    cmd[cmd.index("-o") + 1] = source + ".o"
    del cmd[cmd.index("-MD"):cmd.index("-o")]
    run(*cmd)


def build(out):
    out.mkdir(exist_ok=True, parents=True)
    modules = MODULES
    if "RAD_SEALKV_NATIVE:BOOL=ON" not in Path("CMakeCache.txt").read_text():
        modules = tuple(m for m in MODULES if m != "sealkv")
    registry(modules)
    compile_unit("radiance", "loader.cpp")
    compile_unit("radiance", "oai.cpp")
    compile_unit("radiance", "engine_bringup.cpp")
    compile_unit("rad-convert", "rad_convert.cpp")
    shutil.copyfile("core/librad_core.a", "rc_core.a")
    run("ar", "r", "rc_core.a", "loader.cpp.o", "engine_bringup.cpp.o", "oai.cpp.o")
    link(out,modules)


def link(out,modules):
    for target, name in [("radiance", "rc-engine"), ("rad-convert", "rc-convert")]:
        cmd = link_line(target)
        cmd[cmd.index("-o") + 1] = str(out / name)
        cmd[cmd.index("core/librad_core.a")] = "rc_core.a"
        if target == "rad-convert":
            old, = (x for x in cmd if x.endswith("/rad_convert.cpp.o"))
            cmd[cmd.index(old)] = "rad_convert.cpp.o"
        cmd[1:1] = ["registry.o", *("rc_" + n + ".o" for n in modules)]
        run(*cmd, "-lgomp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("bin", type=Path)
    args = parser.parse_args()
    output = args.bin.resolve()
    os.chdir(args.build)
    build(output)
