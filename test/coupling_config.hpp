// Copyright (c) 2026 T. C. Raymond
// SPDX-License-Identifier: MIT
//
// Turns a test configuration into a coupling-matrix run.

#pragma once

#include <string>
#include <nlohmann/json.hpp>

// Makes every scenario of a magnetoquasistatic `config` a coupling scenario
// at its frequency, and replaces the scenarios of a static one by a single
// coupling scenario named "coupling" (a static matrix depends on no scenario
// parameter). `export_fields` asks for each terminal's solve to be exported.
inline void UseCouplingMatrix(nlohmann::json& config, bool export_fields = false) {
	const bool time_harmonic = config.contains("simulation") &&
		config["simulation"].value("physics_type", std::string{}) == "magnetoquasistatics";
	if (!time_harmonic) {
		config["scenarios"] = nlohmann::json::array({{{"name", "coupling"}}});
	}
	for (auto& scenario : config["scenarios"]) {
		scenario["analysis_type"] = "coupling_matrix";
		scenario.erase("excitations");
		if (export_fields) scenario["export_fields"] = true;
	}
}
