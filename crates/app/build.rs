//! Windows: embeds the icon and version information in the executable.

fn main() {
    println!("cargo:rerun-if-changed=../../assets/attractor-studio.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("../../assets/attractor-studio.ico")
            .set("ProductName", "Attractor Studio")
            .set("FileDescription", env!("CARGO_PKG_DESCRIPTION"))
            .set("LegalCopyright", "MIT OR Apache-2.0");
        if let Err(e) = res.compile() {
            println!("cargo:warning=could not embed Windows resources: {e}");
        }
    }
}
