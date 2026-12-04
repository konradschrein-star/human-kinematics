# Security Policy

## Scope & Research Design

`human-kinematics` is a pure computational neuroscience, human-computer interaction (HCI), and psychomotor modeling library.

By design, this repository:
- Produces **pure mathematical coordinate trajectories and timing vectors** (`x, y, t` and keystroke hold/flight durations).
- Contains **zero operating-system input injection**, **zero pointer or keyboard actuation**, **zero screen capture**, and **zero third-party application or platform integrations**.
- Makes **zero outbound network requests** during library execution, CLI benchmarking, or local server runs (the optional Python stdlib HTTP demo server binds exclusively to `127.0.0.1` unless explicitly overridden by the operator).

## Reporting a Vulnerability

If you discover a security vulnerability in the Python package, optional local API server, or Interactive Motion Lab web application:

1. **Do not open a public GitHub issue** for unpatched vulnerabilities.
2. Submit a private report using **GitHub Security Advisories** ("Report a vulnerability" under the repository's **Security** tab).
3. Include a minimal reproduction, affected version/commit SHA, and expected vs. observed behavior.

We aim to acknowledge reports within 72 hours and publish a coordinated fix once verified.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `1.0.x` | Yes       |

## Responsible Use

This project is licensed under the **PolyForm Noncommercial License 1.0.0** (`LICENSE`). It is provided strictly for noncommercial research, academic study, HCI ergonomics modeling, synthetic accessibility testing, and biomechanics education.
