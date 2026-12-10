use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_objc(src: &str, out_obj: &PathBuf) {
    let status = Command::new("/usr/bin/clang")
        .args([
            "-x",
            "objective-c",
            "-fobjc-arc",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-mmacosx-version-min=15.0",
            "-c",
            src,
            "-o",
        ])
        .arg(out_obj)
        .status()
        .expect("failed to invoke clang");
    assert!(status.success(), "clang failed to compile {}", src);
}

fn main() {
    for f in [
        "objc/metal_bridge.m",
        "objc/metal_bridge.h",
        "objc/qwen3_bridge.m",
        "objc/qwen3_bridge.h",
        "objc/qwen3_w12_bridge.m",
        "objc/qwen3_w12_bridge.h",
        "objc/inkling_bridge.m",
        "objc/inkling_bridge.h",
        "objc/olmoe_bridge.m",
        "objc/olmoe_bridge.h",
        "shaders/probes.metal",
        "shaders/qwen3.metal",
        "shaders/qwen3_w12.metal",
        "shaders/inkling.metal",
        "shaders/olmoe.metal",
    ] {
        println!("cargo:rerun-if-changed={}", f);
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj1 = out_dir.join("metal_bridge.o");
    let obj2 = out_dir.join("qwen3_bridge.o");
    let obj3 = out_dir.join("qwen3_w12_bridge.o");
    let obj4 = out_dir.join("inkling_bridge.o");
    let obj5 = out_dir.join("olmoe_bridge.o");
    let lib_path = out_dir.join("libmetal_bridge.a");

    compile_objc("objc/metal_bridge.m", &obj1);
    compile_objc("objc/qwen3_bridge.m", &obj2);
    compile_objc("objc/qwen3_w12_bridge.m", &obj3);
    compile_objc("objc/inkling_bridge.m", &obj4);
    compile_objc("objc/olmoe_bridge.m", &obj5);

    let status = Command::new("/usr/bin/ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj1)
        .arg(&obj2)
        .arg(&obj3)
        .arg(&obj4)
        .arg(&obj5)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed to archive libmetal_bridge.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=metal_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
