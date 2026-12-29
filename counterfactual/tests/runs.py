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

    def test_legacy(self):
        folder = self.attempt(0,63)
        for p in folder.glob("*.jsonl"):
            p.rename(self.root/p.name)
        self.assertEqual(summarize(self.root,"first",None)["source_versions"],["legacy-unknown"])


if __name__ == "__main__":
    unittest.main()
