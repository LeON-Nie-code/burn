use super::*;
use burn_tensor::{
    TensorData, Tolerance,
    ops::{GridSampleMode, GridSampleOptions, GridSamplePaddingMode},
};

#[test]
fn should_diff_grid_sample_2d_border() {
    assert_boundary_grads(
        GridSamplePaddingMode::Border,
        [[1.0, 1.0], [0.5, 1.5]],
        [[0.0, 4.0], [2.0, 0.0], [0.0, 0.0], [0.0, 4.0]],
    );
}

#[test]
fn should_diff_grid_sample_2d_reflection() {
    assert_boundary_grads(
        GridSamplePaddingMode::Reflection,
        [[1.25, 0.75], [0.75, 1.25]],
        [[0.0, 4.0], [2.0, 0.0], [0.0, 0.0], [-2.0, 4.0]],
    );
}

#[test]
fn should_diff_grid_sample_2d_zeros() {
    assert_boundary_grads(
        GridSamplePaddingMode::Zeros,
        [[1.0, 0.5], [0.5, 1.0]],
        [[2.0, 4.0], [2.0, 4.0], [-6.0, -6.0], [0.0, 0.0]],
    );
}

#[track_caller]
fn assert_boundary_grads(
    padding_mode: GridSamplePaddingMode,
    expected_input: [[f32; 2]; 2],
    expected_grid: [[f32; 2]; 4],
) {
    let device = AutodiffDevice::new();
    let input = TestTensor::<4>::from_data([[[[0.0, 2.0], [4.0, 6.0]]]], &device).require_grad();
    // With align_corners=false, ±0.5 are the outer pixel centers. The last point
    // reflects into the interior, where the x gradient changes sign.
    let grid = TestTensor::<4>::from_data(
        [[[[-0.5, 0.0], [0.0, -0.5], [0.5, 0.5], [2.0, 0.0]]]],
        &device,
    )
    .require_grad();
    let options = GridSampleOptions::new(GridSampleMode::Bilinear).with_padding_mode(padding_mode);
    let output = input.clone().grid_sample_2d(grid.clone(), options);
    let grads = output.sum().backward();

    // Reference gradients from PyTorch F.grid_sample(..., align_corners=False).sum().
    input
        .grad(&grads)
        .unwrap()
        .to_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([[expected_input]]), Tolerance::default());
    grid.grad(&grads)
        .unwrap()
        .to_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([[expected_grid]]), Tolerance::default());
}
