# License Notice
"""
This file is part of the CeresTrain project at https://github.com/dje-dev/CeresTrain.
Copyright (C) 2023- by David Elliott and the CeresTrain Authors.
GNU GPL v3.0 — see <http://www.gnu.org/licenses/>.
"""
# End of License Notice

"""History masking of training batches (data config 'HistoryMaskFraction', 2026-12-04; after Chessformer).

Each position of a TRAINING batch has, independently with probability `fraction`, its history hidden, so the net
also learns to play from a bare position. A masked position is exactly what the loaders hand over for a position
without history (the FILL_IN convention of the TPG writer and of v6_dataset.py: missing history repeats the nearest
real board, a copied board is not a repetition):

    [13..103]   history boards 1..7 := board 0 (channels 0..12)
    [104..111]  repetition flags := 0, the current position's included: without history no repetition is known
                (what NetDef InputHistoryKeep 0 does for every position, and what a record built from a bare
                position carries)

Everything else is left alone: castling 112..115, rule-50 116, 117, the e.p. byte 118, 119..136 and any aux channels
from 137. The e.p. byte is derived from history boards 0 / 1 by the DirectFromV6 loader (and baked into the record
by the TPG writer) BEFORE this mask; it stays, as a bare position also carries its e.p. square. The targets are
untouched.

Applied by train.py to the squares tensor of each fetched batch after the move to the device (one place for
TPGDataset and DirectFromV6: both hand over float squares, one-hot = 1.0), never in eval or export. The model is not
involved, so the exported graph and the serving input are unchanged.
"""

import torch

NUM_HISTORY_BOARDS = 8
BOARD_CHANNELS = 13
HISTORY_END = NUM_HISTORY_BOARDS * BOARD_CHANNELS    # 104: first repetition flag
REPETITION_END = HISTORY_END + NUM_HISTORY_BOARDS    # 112: first castling channel


def make_history_mask_generator(device, seed, rank: int = 0) -> torch.Generator:
  """The mask's own random stream: other draws of the run (dropout, sampling) are the same with and without the
  option, and under DDP every rank gets a different stream (the ranks otherwise seed identically). `seed` None =
  taken from the global generator (unseeded run: differs from run to run, as everything else then does)."""
  if seed is None:
    seed = int(torch.randint(0, 2 ** 31 - 1, (1,)).item())
  g = torch.Generator(device=device)
  g.manual_seed((int(seed) * 1000003 + 0x4D5 * 4099 + int(rank) * 7919) % (2 ** 63))
  return g


def apply_history_mask(squares: torch.Tensor, fraction: float, generator: torch.Generator = None):
  """Masks the history of a random subset of the positions of `squares` [B, 64, C >= 112] IN PLACE (whole positions:
  a position is masked completely or not at all). Returns the number of masked positions (a 0-dim tensor on the
  squares' device, so the caller decides when to synchronise; int 0 when off). fraction <= 0: nothing is drawn and
  nothing is touched."""
  if fraction <= 0:
    return 0
  assert squares.dim() == 3 and squares.shape[2] >= REPETITION_END, tuple(squares.shape)
  B = squares.shape[0]
  if fraction >= 1:
    sel = torch.ones(B, dtype=torch.bool, device=squares.device)
  else:
    sel = torch.rand(B, device=squares.device, generator=generator) < fraction
  s = sel[:, None, None]
  board0 = squares[:, :, :BOARD_CHANNELS]
  squares[:, :, BOARD_CHANNELS:HISTORY_END] = torch.where(s, board0.repeat(1, 1, NUM_HISTORY_BOARDS - 1),
                                                          squares[:, :, BOARD_CHANNELS:HISTORY_END])
  squares[:, :, HISTORY_END:REPETITION_END] = torch.where(s, torch.zeros_like(squares[:, :, HISTORY_END:REPETITION_END]),
                                                          squares[:, :, HISTORY_END:REPETITION_END])
  return sel.sum()
