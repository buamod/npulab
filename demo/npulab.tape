# VHS demo recording script for npulab
# Install VHS: brew install vhs
# Record:     cd ~/code/npulab && vhs demo/npulab.tape
# Output:     assets/npulab-demo.gif

Output assets/npulab-demo.gif
Set FontSize 18
Set Width 1400
Set Height 900
Set Padding 20
Set Theme "Dracula"
Set TypingSpeed 35ms

Type "npulab --version"
Enter
Sleep 1s

Type "clear"
Enter
Type "npulab system"
Enter
Sleep 3s

Type "clear"
Enter
Type "npulab run fastvit-t8-coreml --input assets/sample-photo.png"
Enter
Sleep 4s

Type "clear"
Enter
Type "npulab verify ~/.cache/npulab/models/apple--coreml-FastViT-T8/FastViTT8F16.mlpackage --machine-id reference-m4-max --report $(mktemp -d)/fastvit.json --iterations 5"
Enter
Sleep 7s

Type "clear"
Enter
Type "npulab stack --profile cyber"
Enter
Sleep 5s

Type "clear"
Enter
Type "npulab"
Enter
Sleep 4s
Type "f"
Sleep 1s
Type "f"
Sleep 1s
Type "c"
Sleep 4s
Type "q"
Sleep 1s
Type "q"
Sleep 1s
