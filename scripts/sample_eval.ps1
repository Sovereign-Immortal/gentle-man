# Run 5 BERT + 5 SLM + 5 RAG smoke prompts using **original dataset lines** (in-distribution).
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$out = "docs\sample_eval_raw.txt"
Remove-Item $out -ErrorAction SilentlyContinue

# Real clipped user/assistant lines from data.txt (not paraphrased outside the corpus).
$bert = @(
  @{
    user = "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank."
    reply = "Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or"
  },
  @{
    user = "Summary of the previous chapter: Alice, after following the White Rabbit, finds herself in a neat little house where she encounters a bottle labeled with no instructions."
    reply = "The Caterpillar and Alice looked at each other for some time in silence: at last the Caterpillar took the hookah out of its mouth, and addressed her in a languid, sleepy voice."
  },
  @{
    user = "Summary of the previous chapter: Alice encounters a Fish-Footman and a Frog-Footman who are delivering an invitation from the Queen to the Duchess for a croquet game."
    reply = "There was a table set out under a tree in front of the house, and the March Hare and the Hatter were having tea at it: a Dormouse was sitting between them, fast asleep, and the other two were using"
  },
  @{
    user = "Summary of the previous chapter: Alice, who had never been to a court of justice before, finds herself in a peculiar court presided over by the King and Queen of Hearts."
    reply = "Here! cried Alice, quite forgetting in the flurry of the moment how large she had grown in the last few minutes, and she jumped up in such a hurry that she tipped over the jury-box with the edge of"
  },
  @{
    user = "Summary of the previous chapter: Lord Henry's influence on Dorian Gray and Basil Hallward is complex and multifaceted."
    reply = "As they entered they saw Dorian Gray. He was seated at the piano, with his back to them, turning over the pages of a volume of Schumann's Forest Scenes. You must lend me these, Basil, he cried."
  }
)

# Same real user lines for SLM / RAG (in-distribution prompts only).
$gens = @(
  $bert[0].user,
  $bert[1].user,
  $bert[2].user,
  $bert[3].user,
  $bert[4].user
)

function Log([string]$s) {
  Add-Content -Path $out -Value $s
  Write-Host $s
}

Log "===== BERT x5 ====="
$i = 1
foreach ($b in $bert) {
  Log "`n--- BERT test $i ---"
  $args = @("run","--release","--","bert","--device","cpu","--infer","--user",$b.user,"--reply",$b.reply)
  & cargo @args 2>&1 | ForEach-Object { Log ($_ | Out-String).TrimEnd() }
  $i++
}

Log "`n===== SLM x5 ====="
$i = 1
foreach ($p in $gens) {
  Log "`n--- SLM test $i ---"
  $args = @("run","--release","--","slm","--device","cpu","--infer","--prompt",$p)
  & cargo @args 2>&1 | ForEach-Object { Log ($_ | Out-String).TrimEnd() }
  $i++
}

Log "`n===== RAG+Boss x5 ====="
$i = 1
foreach ($p in $gens) {
  Log "`n--- RAG test $i ---"
  $args = @("run","--release","--","rag","--device","cpu","--prompt",$p,"--top-k","3")
  "quit" | & cargo @args 2>&1 | ForEach-Object { Log ($_ | Out-String).TrimEnd() }
  $i++
}

Log "`nDONE -> $out"
