"""Tests for neural network architectures."""

import torch
import pytest
from src.networks import QNetwork, FeedforwardQNetwork, ConvolutionalQNetwork, TransformerQNetwork


class TestQNetwork:
    """Test abstract Q-network base class."""

    def test_cannot_instantiate(self):
        """QNetwork cannot be instantiated directly."""
        with pytest.raises(TypeError):
            QNetwork()

    def test_input_shape(self):
        """get_input_shape returns correct dimensions."""
        network = FeedforwardQNetwork()
        assert network.get_input_shape() == (6, 7)

    def test_output_size(self):
        """get_output_size returns correct action count."""
        network = FeedforwardQNetwork()
        assert network.get_output_size() == 7


class TestFeedforwardQNetwork:
    """Test feedforward Q-network."""

    def test_initialization_default(self):
        """Network initializes with default hidden sizes."""
        network = FeedforwardQNetwork()
        assert isinstance(network, QNetwork)

    def test_initialization_custom(self):
        """Network initializes with custom hidden sizes."""
        network = FeedforwardQNetwork(hidden_sizes=(64, 64, 64))
        assert isinstance(network, QNetwork)

    def test_forward_single_state(self):
        """Forward pass works with single state (6, 7)."""
        network = FeedforwardQNetwork()
        state = torch.zeros(6, 7)

        q_values = network(state)

        assert q_values.shape == (7,)
        assert q_values.dtype == torch.float32

    def test_forward_single_state_batched(self):
        """Forward pass works with single state (1, 6, 7)."""
        network = FeedforwardQNetwork()
        state = torch.zeros(1, 6, 7)

        q_values = network(state)

        assert q_values.shape == (1, 7)
        assert q_values.dtype == torch.float32

    def test_forward_batch(self):
        """Forward pass works with batch of states."""
        network = FeedforwardQNetwork()
        batch_size = 32
        states = torch.zeros(batch_size, 6, 7)

        q_values = network(states)

        assert q_values.shape == (batch_size, 7)
        assert q_values.dtype == torch.float32

    def test_different_inputs_different_outputs(self):
        """Different board states produce different Q-values."""
        network = FeedforwardQNetwork()

        state1 = torch.zeros(6, 7)
        state2 = torch.ones(6, 7)

        q1 = network(state1)
        q2 = network(state2)

        assert not torch.allclose(q1, q2)

    def test_gradient_flow(self):
        """Gradients flow through network correctly."""
        network = FeedforwardQNetwork()
        state = torch.zeros(6, 7, requires_grad=True)

        q_values = network(state)
        loss = q_values.sum()
        loss.backward()

        # Check gradients exist
        for param in network.parameters():
            assert param.grad is not None

    def test_batch_consistency(self):
        """Single state and batched single state produce same output."""
        network = FeedforwardQNetwork()
        network.eval()  # Disable dropout if any

        state_single = torch.randn(6, 7)
        state_batched = state_single.unsqueeze(0)

        with torch.no_grad():
            q_single = network(state_single)
            q_batched = network(state_batched)

        assert torch.allclose(q_single, q_batched.squeeze(0))

    def test_output_range(self):
        """Q-values can be any real number."""
        network = FeedforwardQNetwork()
        state = torch.randn(6, 7)

        q_values = network(state)

        # Q-values should be real numbers (not NaN or Inf)
        assert torch.all(torch.isfinite(q_values))

    def test_architecture_layers(self):
        """Network has correct layer structure."""
        network = FeedforwardQNetwork(hidden_sizes=(128, 128))

        # Should have: Linear -> ReLU -> Linear -> ReLU -> Linear
        assert len(network.network) == 5

        # Check layer types
        assert isinstance(network.network[0], torch.nn.Linear)
        assert isinstance(network.network[1], torch.nn.ReLU)
        assert isinstance(network.network[2], torch.nn.Linear)
        assert isinstance(network.network[3], torch.nn.ReLU)
        assert isinstance(network.network[4], torch.nn.Linear)

        # Check dimensions
        assert network.network[0].in_features == 42  # 6 * 7
        assert network.network[0].out_features == 128
        assert network.network[2].in_features == 128
        assert network.network[2].out_features == 128
        assert network.network[4].in_features == 128
        assert network.network[4].out_features == 7


class TestConvolutionalQNetwork:
    """Test CNN Q-network — same shape-contract as feedforward."""

    def test_is_q_network(self):
        assert isinstance(ConvolutionalQNetwork(), QNetwork)

    def test_forward_single_state(self):
        net = ConvolutionalQNetwork()
        q = net(torch.zeros(6, 7))
        assert q.shape == (7,)
        assert q.dtype == torch.float32

    def test_forward_single_state_batched(self):
        net = ConvolutionalQNetwork()
        q = net(torch.zeros(1, 6, 7))
        assert q.shape == (1, 7)

    def test_forward_batch(self):
        net = ConvolutionalQNetwork()
        q = net(torch.zeros(32, 6, 7))
        assert q.shape == (32, 7)

    def test_output_finite(self):
        net = ConvolutionalQNetwork()
        q = net(torch.randint(0, 3, (6, 7)).float())
        assert torch.all(torch.isfinite(q))

    def test_batch_consistency(self):
        net = ConvolutionalQNetwork()
        net.eval()
        state = torch.randint(0, 3, (6, 7)).float()
        with torch.no_grad():
            q_single = net(state)
            q_batched = net(state.unsqueeze(0))
        assert torch.allclose(q_single, q_batched.squeeze(0))

    def test_gradient_flow(self):
        net = ConvolutionalQNetwork()
        q = net(torch.zeros(4, 6, 7))
        q.sum().backward()
        for p in net.parameters():
            assert p.grad is not None

    def test_custom_channels(self):
        net = ConvolutionalQNetwork(channels=(16, 32), head_hidden=64)
        q = net(torch.zeros(8, 6, 7))
        assert q.shape == (8, 7)

    def test_two_channel_encoding(self):
        """Own=1 and opp=2 cells must produce distinct Q-values from empty board."""
        net = ConvolutionalQNetwork()
        net.eval()
        empty = torch.zeros(6, 7)
        own = torch.zeros(6, 7)
        own[5, 3] = 1.0
        opp = torch.zeros(6, 7)
        opp[5, 3] = 2.0
        with torch.no_grad():
            q_empty = net(empty)
            q_own = net(own)
            q_opp = net(opp)
        assert not torch.allclose(q_empty, q_own)
        assert not torch.allclose(q_own, q_opp)


class TestTransformerQNetwork:
    """Test Transformer Q-network — same shape-contract as feedforward."""

    def test_is_q_network(self):
        assert isinstance(TransformerQNetwork(), QNetwork)

    def test_forward_single_state(self):
        net = TransformerQNetwork()
        q = net(torch.zeros(6, 7))
        assert q.shape == (7,)
        assert q.dtype == torch.float32

    def test_forward_single_state_batched(self):
        net = TransformerQNetwork()
        q = net(torch.zeros(1, 6, 7))
        assert q.shape == (1, 7)

    def test_forward_batch(self):
        net = TransformerQNetwork()
        q = net(torch.zeros(32, 6, 7))
        assert q.shape == (32, 7)

    def test_output_finite(self):
        net = TransformerQNetwork()
        q = net(torch.randint(0, 3, (6, 7)).float())
        assert torch.all(torch.isfinite(q))

    def test_batch_consistency(self):
        net = TransformerQNetwork()
        net.eval()
        state = torch.randint(0, 3, (6, 7)).float()
        with torch.no_grad():
            q_single = net(state)
            q_batched = net(state.unsqueeze(0))
        assert torch.allclose(q_single, q_batched.squeeze(0))

    def test_gradient_flow(self):
        net = TransformerQNetwork()
        q = net(torch.zeros(4, 6, 7))
        q.sum().backward()
        for p in net.parameters():
            assert p.grad is not None

    def test_custom_hyperparams(self):
        net = TransformerQNetwork(d_model=32, nhead=2, num_layers=1, dim_feedforward=64)
        q = net(torch.zeros(8, 6, 7))
        assert q.shape == (8, 7)
