# 003: Two questions about a picture, two kinds of features

## Context

The coursework version mixed all image features into one vector and clustered it. The clusters
followed the machines' colours, not their types: colour decides most of the variance.

## Decision

Two detectors, each with the feature that fits its question:

- **"Is this the machine I am standing at?"** Colour, one Gaussian per known machine. The robot
  knows from the map where it stands, so it knows which machine to expect.
- **"Is this the right type of machine?"** Shape: HOG edges and a small encoder that learns from grey
  pictures without labels. One Gaussian mixture per type.

A third check compares neighbouring pictures and catches a looped camera feed.

## Alternatives

- **One vector for everything:** colour drowns the shape.
- **Deep embedded clustering (DEC):** tested and kept for comparison. It catches 1% of the faked
  pictures.
- **A pretrained network:** not tested.

## Consequences

- A machine that pretends to be another one is caught 97% of the time.
- No detector catches small stickers half of the time, even at 8x8 pixels.
- The encoder flags 28% of the pictures of honest new machines, because it knows only the old ones.
