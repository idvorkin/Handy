import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface NoiseReductionProps {
  descriptionMode?: "tooltip" | "inline";
  grouped?: boolean;
}

export const NoiseReduction: React.FC<NoiseReductionProps> = ({
  descriptionMode = "tooltip",
  grouped = false,
}) => {
  const { t } = useTranslation();
  const { getSetting, updateSetting, isUpdating } = useSettings();
  const enabled = getSetting("noise_reduction") ?? false;

  return (
    <ToggleSwitch
      checked={enabled}
      onChange={(enabled) => updateSetting("noise_reduction", enabled)}
      isUpdating={isUpdating("noise_reduction")}
      label={t("settings.advanced.noiseReduction.title")}
      description={t("settings.advanced.noiseReduction.description")}
      descriptionMode={descriptionMode}
      grouped={grouped}
    />
  );
};
