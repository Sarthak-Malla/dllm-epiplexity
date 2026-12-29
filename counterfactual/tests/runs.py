"""Run python -m counterfactual.tests.runs. All synthetic artifacts stay in a temporary directory."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ..analysis.runs import cohort, finish, start, summarize, TASKS


class Recording(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def attempt(self, shard, job, failure=0):
        folder = self.root/"E02"/f"job-{job}-r0"
        with patch.dict(os.environ, SLURM_JOB_ID=str(job), SLURM_ARRAY_TASK_ID=str(shard)):
            start(folder, "pair", cohort(shard).start, len(cohort(shard)))
        for task in TASKS:
            with (folder/f"pair-{shard}-{task}-{job}.jsonl").open("x") as out:
                for i in cohort(shard):
                    print(json.dumps(dict(task=task, doc=i, index=i, prompt_hash=str(i),
                        base_grade=i%2, frames=[dict(kind="D0",quarter=0,terminal_only=False,
                        terminal_involved=False)], trials=[])), file=out)
        finish(folder,failure)
        return folder

    def test_log_paths(self):
        root = Path(__file__).resolve().parents[2]
        for i, launcher in enumerate(("pilot", "diagnostic")):
            script = (root/"counterfactual"/"slurm"/f"{launcher}.sbatch").read_text()
            name = script.split("#SBATCH --job-name=")[1].splitlines()[0]
            self.assertIn("export CF_SPLIT_LOGS=1", script)
            with patch.dict(os.environ, CF_SPLIT_LOGS="1", SLURM_JOB_NAME=name):
                folder = self.attempt(0, 80+i)
            record = json.loads((folder/"manifest.json").read_text())
            for key, flag, ext in (("stdout","output","out"), ("stderr","error","err")):
                self.assertIn(f"#SBATCH --{flag}={root}/.logs/%x-%j.{ext}", script)
                self.assertEqual(record[key], str(root/".logs"/f"{name}-{80+i}.{ext}"))
        with patch.dict(os.environ, CF_SPLIT_LOGS="", SLURM_JOB_NAME="cf-transfer"):
            folder = self.attempt(0, 82)
        legacy = json.loads((folder/"manifest.json").read_text())
        self.assertTrue(legacy["log"].endswith("/results/cf-transfer-82.log"))

    def test_stages(self):
        self.attempt(0,50)
        self.assertEqual(summarize(self.root,"first",None)["tasks"]["gsm8k"]["prompts"],4)
        with self.assertRaises(ValueError):
            summarize(self.root,"full",None)
        for i in range(1,6):
            self.attempt(i,50+i)
        result = summarize(self.root,"full",None)
        self.assertEqual(result["tasks"]["humaneval"]["base_correct"],32)
        self.assertEqual(len(result["inputs"]),12)

    def test_retry_and_tampering(self):
        self.attempt(0,61,1)
        with self.assertRaises(ValueError):
            summarize(self.root,"first",None)
        folder = self.attempt(0,62)
        with self.assertRaises(ValueError):
            summarize(self.root,"first",None)
        summarize(self.root,"first",["62"])
        next(folder.glob("*.jsonl")).write_text("")
        with self.assertRaises(ValueError):
            summarize(self.root,"first",["62"])

    def test_complement(self):
        from ..analysis.complement import evaluate
        from ..tasks.registry import SIZES
        for i in range(6):
            self.attempt(i, 70+i)
        ref = summarize(self.root, "full", None)
        folder = self.root/"E07"/"job-99-r0"
        start(folder, "standalone-a", 0, 64)
        (folder/"reference.json").write_text(json.dumps(ref))
        for task in TASKS:
            with (folder/f"{task}.jsonl").open("x") as out:
                for i in range(64):
                    print(json.dumps(dict(task=task, doc=i, index=i, prompt_hash=str(i),
                        grade=(i//2)%2, output=[1]*SIZES[task], calls=64, seconds=1)), file=out)
        finish(folder, 0)
        self.assertEqual(json.loads((folder/"manifest.json").read_text())["state"], "complete")
        for table in evaluate(folder)["tasks"].values():
            self.assertEqual(table["oracle_correct"], 48)
            self.assertEqual(table["headroom_over_b_pp"], 25)
            self.assertEqual(list(table["counts"].values()), [16]*4)
        path = folder/"gsm8k.jsonl"
        original = path.read_text()
        for bad in (original.replace('"prompt_hash": "0"', '"prompt_hash": "wrong"'),
                    original.split("\n", 1)[1], original+original):
            path.write_text(bad)
            with self.assertRaises(ValueError):
                evaluate(folder)
        path.write_text(original)
        (self.root/next(iter(ref["inputs"]))).write_text("")
        with self.assertRaises(ValueError):
            evaluate(folder)

    def test_legacy(self):
        folder = self.attempt(0,63)
        for p in folder.glob("*.jsonl"):
            p.rename(self.root/p.name)
        self.assertEqual(summarize(self.root,"first",None)["source_versions"],["legacy-unknown"])


if __name__ == "__main__":
    unittest.main()
