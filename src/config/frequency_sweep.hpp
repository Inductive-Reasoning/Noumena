// Copyright (c) 2026 T. C. Raymond
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

// The frequencies a scenario's "frequency" names, in the order given: a number,
// an array of numbers, or a sweep {"scale": "linear" | "log", "start", "stop",
// "points"} whose end points are exactly start and stop. The value must be
// well formed; ConfigValidator checks it.
inline std::vector<double> ScenarioFrequencies(const nlohmann::json& frequency) {
	if (frequency.is_number()) return {frequency.get<double>()};
	if (frequency.is_array()) return frequency.get<std::vector<double>>();

	const std::string scale = frequency.at("scale").get<std::string>();
	const double start = frequency.at("start").get<double>();
	const double stop = frequency.at("stop").get<double>();
	const int points = frequency.at("points").get<int>();
	std::vector<double> frequencies;
	for (int i = 0; i < points; ++i) {
		if (points == 1) {
			frequencies.push_back(start);
		}
		else if (i == points - 1) {
			frequencies.push_back(stop);
		}
		else {
			const double fraction = static_cast<double>(i) / (points - 1);
			frequencies.push_back(scale == "log"
				? std::exp(std::log(start) + fraction * (std::log(stop) - std::log(start)))
				: start + fraction * (stop - start));
		}
	}
	return frequencies;
}
