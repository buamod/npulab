use clap::Parser;

#[derive(Parser)]
#[command(name = "npulab", version, about = "Local AI hardware lab")]
struct Cli {}

fn main() {
    let _cli = Cli::parse();
    println!("npulab {}", npulab::VERSION);
}
