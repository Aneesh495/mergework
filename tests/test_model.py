import unittest
import numpy as np
from mergework import model
from mergework.vocab import Vocab
from mergework.files import Error


class Model(unittest.TestCase):
    def test_causal_and_gradient(self):
        vocab = Vocab("bpe")
        w = model.init(vocab, 3)
        ids = [257, 4, 6, 3]
        logits, back = model.forward(w, ids)
        prefix, _ = model.forward(w, ids[:2])
        np.testing.assert_allclose(logits[:2], prefix, atol=1e-12)
        grads = back(model.softmax(logits))
        for name, tensor in w.items():
            idx = np.unravel_index(abs(grads[name]).argmax(), tensor.shape)
            saved = tensor[idx]
            values = []
            for d in [-1e-5, 1e-5]:
                tensor[idx] = saved + d
                values.append(np.logaddexp.reduce(model.forward(w, ids)[0], axis=1).sum())
            tensor[idx] = saved
            self.assertAlmostEqual((values[1] - values[0])/2e-5, grads[name][idx], places=6)

    def test_expand(self):
        old = Vocab("bpe")
        new = old.append(97, 98)
        w = model.init(old, 1)
        wire = model.pack(old, w, 0)
        target = model.expand(old, new, wire)
        expanded, steps = model.unpack(new, target)
        self.assertEqual(steps, 0)
        for name, tensor in w.items():
            np.testing.assert_array_equal(tensor, expanded[name][:len(tensor)])
        with self.assertRaises(Error):
            model.unpack(new, wire)
        with self.assertRaises(Error):
            model.expand(new, old, target)
