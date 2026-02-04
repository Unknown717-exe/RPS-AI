"""
RPS AI — rock-paper-scissors player with pattern analysis and learning.

Features:
- `RPSAI` class using an order-2 Markov-like transition model plus frequency fallback.
- Update history with opponent moves and increment transition counts.
- Predict opponent's next move and choose the winning response.
- Save/load model to `rps_model.json` for persistence across runs.
- CLI play loop: human vs AI, simulation mode vs random or patterned bots, and show stats.

Usage:
Run `python AI.py` to start interactive mode. Type `help` in the prompt.
"""

import json
import random
import os
from collections import defaultdict, Counter, deque
from typing import List, Tuple

MOVES = ['rock', 'paper', 'scissors']
WIN_MAP = {'rock': 'scissors', 'paper': 'rock', 'scissors': 'paper'}  # what each move beats
MODEL_FILE = 'rps_model.json'


def beats(a: str, b: str) -> int:
	"""Return 1 if a beats b, -1 if a loses to b, 0 if tie."""
	if a == b:
		return 0
	return 1 if WIN_MAP[a] == b else -1


class RPSAI:
	"""AI that predicts opponent moves using transition counts.

	Model:
	- Keeps counts of sequences of the last N moves mapping to next move counts.
	- Uses order (context length) up to 2 by default. Falls back to frequency when needed.
	"""

	def __init__(self, order: int = 2):
		self.order = order
		# mapping: context tuple -> Counter of next moves
		self.transitions = defaultdict(Counter)
		self.global_counts = Counter()
		self.history = deque(maxlen=1000)  # opponent moves history

	def update(self, opponent_move: str):
		"""Update model with the opponent's last move."""
		if opponent_move not in MOVES:
			return
		context = tuple(list(self.history)[-self.order:]) if len(self.history) >= 1 else tuple()
		# Use variable-length contexts: update for all suffix contexts up to order
		for k in range(0, min(self.order, len(self.history)) + 1):
			ctx = tuple(list(self.history)[-k:]) if k > 0 else tuple()
			self.transitions[ctx][opponent_move] += 1
		self.global_counts[opponent_move] += 1
		self.history.append(opponent_move)

	def predict(self) -> str:
		"""Predict the opponent's next move. Uses the longest matching context first."""
		# Try longest possible context
		for k in range(self.order, -1, -1):
			if k == 0:
				counts = self.global_counts
			else:
				ctx = tuple(list(self.history)[-k:]) if len(self.history) >= k else None
				if not ctx:
					continue
				counts = self.transitions.get(ctx, None)
			if counts and sum(counts.values()) > 0:
				# choose most likely move (break ties randomly)
				max_count = max(counts.values())
				candidates = [m for m, c in counts.items() if c == max_count]
				return random.choice(candidates)
		# fallback random
		return random.choice(MOVES)

	def choose_move(self) -> str:
		"""Choose the move that beats the predicted opponent move."""
		pred = self.predict()
		# choose move that beats pred
		for move, beats_move in WIN_MAP.items():
			if beats_move == pred:
				return move
		return random.choice(MOVES)

	def save(self, path: str = MODEL_FILE):
		data = {
			'order': self.order,
			'transitions': {','.join(ctx): dict(cnt) for ctx, cnt in self.transitions.items()},
			'global_counts': dict(self.global_counts)
		}
		with open(path, 'w', encoding='utf-8') as f:
			json.dump(data, f, indent=2)

	def load(self, path: str = MODEL_FILE):
		if not os.path.exists(path):
			return
		with open(path, 'r', encoding='utf-8') as f:
			data = json.load(f)
		self.order = data.get('order', self.order)
		self.transitions = defaultdict(Counter)
		for ctx_s, cnt in data.get('transitions', {}).items():
			ctx = tuple(ctx_s.split(',')) if ctx_s != '' else tuple()
			# filter empty strings
			ctx = tuple(m for m in ctx if m)
			self.transitions[ctx] = Counter(cnt)
		self.global_counts = Counter(data.get('global_counts', {}))


def human_vs_ai(ai: RPSAI):
	print('Type rock/paper/scissors to play, stats, save, or quit')
	wins = losses = ties = 0
	rounds = 0
	while True:
		s = input('Your move> ').strip().lower()
		if s in ('quit', 'q', 'exit'):
			break
		if s == 'help':
			print('Commands: rock, paper, scissors, stats, save, quit')
			continue
		if s == 'stats':
			print(f'Rounds: {rounds} Wins: {wins} Losses: {losses} Ties: {ties}')
			continue
		if s == 'save':
			ai.save()
			print(f'Model saved to {MODEL_FILE}')
			continue
		if s not in MOVES:
			print('Invalid move. Try rock/paper/scissors or help')
			continue
		ai_move = ai.choose_move()
		result = beats(ai_move, s)
		if result == 1:
			wins += 1
			print(f'AI played {ai_move} — AI wins')
		elif result == -1:
			losses += 1
			print(f'AI played {ai_move} — You win')
		else:
			ties += 1
			print(f'AI played {ai_move} — Tie')
		rounds += 1
		ai.update(s)


def simulate(ai: RPSAI, opponent_fn, rounds: int = 1000) -> Tuple[int, int, int]:
	wins = losses = ties = 0
	for _ in range(rounds):
		opp = opponent_fn()
		ai_move = ai.choose_move()
		res = beats(ai_move, opp)
		if res == 1:
			wins += 1
		elif res == -1:
			losses += 1
		else:
			ties += 1
		ai.update(opp)
	return wins, losses, ties


def random_opponent():
	return random.choice(MOVES)


def cycle_opponent():
	# cycles rock -> paper -> scissors -> rock ...
	if not hasattr(cycle_opponent, 'i'):
		cycle_opponent.i = 0
	m = MOVES[cycle_opponent.i % 3]
	cycle_opponent.i += 1
	return m


def biased_opponent():
	# favors rock 60%
	return random.choices(MOVES, weights=[0.6, 0.2, 0.2])[0]


def main():
	ai = RPSAI(order=2)
	ai.load()
	print('RPS AI — interactive. Type "help" for commands.')
	while True:
		cmd = input('(mode) [play/sim/exit]> ').strip().lower()
		if cmd in ('exit', 'quit', 'q'):
			break
		if cmd in ('play', 'p'):
			human_vs_ai(ai)
			continue
		if cmd in ('sim', 's'):
			mode = input('Opponent [random/cycle/biased]> ').strip().lower()
			rounds = input('Rounds (default 1000)> ').strip()
			rounds = int(rounds) if rounds.isdigit() else 1000
			# fresh ai copy for fair sim
			sim_ai = RPSAI(order=2)
			if mode == 'cycle':
				opp = cycle_opponent
			elif mode == 'biased':
				opp = biased_opponent
			else:
				opp = random_opponent
			wins, losses, ties = simulate(sim_ai, opp, rounds=rounds)
			print(f'Sim finished — Rounds={rounds} Wins={wins} Losses={losses} Ties={ties}')
			# show rates
			print(f'Win rate: {wins/rounds:.3f} Loss rate: {losses/rounds:.3f} Tie rate: {ties/rounds:.3f}')
			# allow saving learned model from sim
			if input('Save simulation-trained model? (y/N)> ').strip().lower() == 'y':
				sim_ai.save()
				print('Saved.')
			continue
		print('Unknown command. Use play, sim, or exit.')


if __name__ == '__main__':
	main()

