printf '%s\n' \
  'use burn::{' \
  '    store::{BurnpackStore, ModuleSnapshot},' \
  '    tensor::Device,' \
  '};' \
  'use burn_dinov3::{' \
  '    vit_base, vit_huge_plus, vit_large, vit_large_plus, vit_small, vit_small_plus, vit_7b,' \
  '};' \
  'use std::env;' \
  '' \
  'fn main() {' \
  '    let args: Vec<String> = env::args().collect();' \
  '    if args.len() != 4 {' \
  '        eprintln!("Usage: {} <arch> <input.pth> <output.bpk>", args[0]);' \
  '        eprintln!("  arch: vits16 | vits16plus | vitb16 | vitl16 | vitl16plus | vith16plus | vit7b16");' \
  '        std::process::exit(1);' \
  '    }' \
  '' \
  '    let device = Device::default();' \
  '    let mut model = match args[1].as_str() {' \
  '        "vits16" => vit_small(16, &device),' \
  '        "vits16plus" => vit_small_plus(16, &device),' \
  '        "vitb16" => vit_base(16, &device),' \
  '        "vitl16" => vit_large(16, &device),' \
  '        "vitl16plus" => vit_large_plus(16, &device),' \
  '        "vith16plus" => vit_huge_plus(16, &device),' \
  '        "vit7b16" => vit_7b(16, &device),' \
  '        other => {' \
  '            eprintln!("Unknown arch: {other}");' \
  '            std::process::exit(1);' \
  '        }' \
  '    };' \
  '' \
  '    let res = model.load_meta_pytorch(&args[2]).expect("Failed to load .pth");' \
  '    println!("{res}");' \
  '' \
  '    let mut store = BurnpackStore::from_file(&args[3]);' \
  '    model.save_into(&mut store).expect("Failed to save .bpk");' \
  '    println!("Saved {}", args[3]);' \
  '}' > ~/burn_dinov3/examples/to_bpk.rs

