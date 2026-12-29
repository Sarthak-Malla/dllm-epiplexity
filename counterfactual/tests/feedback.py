"""Run python -m counterfactual.tests.feedback on CPU without model weights."""
import unittest

import torch

from ..decoding.feedback import Prefix, prompt_weights, spans


class ByteTokenizer:
    all_special_ids = [0]

    def __init__(self, pieces=None):
        self.pieces = pieces or {}

    def get_added_vocab(self):
        return {"!": 0}

    def convert_ids_to_tokens(self, ids):
        return [self.pieces.get(i, chr(i)) for i in ids]

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        raw = "".join(self.convert_ids_to_tokens(ids)).encode("latin1")
        return raw.decode(errors="replace")


class Feedback(unittest.TestCase):
    def test_span_boundaries(self):
        self.assertEqual(spans("ab🙂x中", 3), [(0,2), (2,6), (6,7), (7,10)])
        for text in ("", "\ufffd"):
            with self.assertRaises(ValueError):
                spans(text)

    def test_pooling(self):
        tok = ByteTokenizer({1:"[a", 2:"bcd", 3:"e]"})
        read, write = prompt_weights(tok,[1,2,3],"abcde",ord_map(),width=2)
        torch.testing.assert_close(read, torch.tensor([[.5,.5,0],[0,1,0],[0,0,1]]))
        torch.testing.assert_close(write, torch.tensor([[.5,0,0],[1/3,2/3,0],[0,0,.5]]))

    def test_byte_split(self):
        tok = ByteTokenizer()
        read, write = prompt_weights(tok,tok.encode("[\n🙂]"),"\n🙂",ord_map(),width=4)
        torch.testing.assert_close(read.sum(1), torch.ones(2))
        torch.testing.assert_close(write.sum(1), torch.tensor([0.,1,1,1,1,1,0]))
        self.assertEqual(read[1].count_nonzero().item(), 4)

    def test_reject_bad_input(self):
        tok = ByteTokenizer({0:"!"})
        for ids,user in [([0],"!"), (tok.encode("aaa"),"aa"), (tok.encode("ab"),"x")]:
            with self.assertRaises(ValueError):
                prompt_weights(tok,ids,user,ord_map())

    def test_pending_bytes_and_fixed_history(self):
        tok = ByteTokenizer()
        ids = tok.encode("a🙂")
        p, status = Prefix().advance(tok,tok,ids[:1],5)
        self.assertEqual(status,"accepted")
        for prefix,capacity,expected in [(ids[:2],5,"invalid"),(ids,4,"overflow"),([97,0],5,"invalid")]:
            failed, status = p.advance(tok,tok,prefix,capacity)
            self.assertIs(failed,p)
            self.assertEqual(status,expected)
        q, status = p.advance(tok,tok,ids,5)
        self.assertEqual(status,"accepted")
        self.assertEqual(q.donor,tuple(ids))
        for invalid in (ids,[98]*6):
            with self.assertRaises(ValueError):
                q.advance(tok,tok,invalid,10)

    def test_joint_decode_mismatch(self):
        class Unstable(ByteTokenizer):
            def decode(self, ids, **kwargs):
                return "changed" if len(ids)>1 else super().decode(ids)
        src, dst = ByteTokenizer(), Unstable()
        p, _ = Prefix().advance(src,dst,[97],3)
        self.assertEqual(p.advance(src,dst,[97,98],3),(p,"mismatch"))


def ord_map():
    return {chr(i):i for i in range(256)}


if __name__ == "__main__":
    unittest.main()
