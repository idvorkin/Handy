import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface VoiceBoostProps {
  descriptionMode?: "tooltip" | "inline";
  grouped?: boolean;
}

export const VoiceBoost: React.FC<VoiceBoostProps> = ({
  descriptionMode = "tooltip",
  grouped = false,
}) => {
  const { t } = useTranslation();
  const { getSetting, updateSetting, isUpdating } = useSettings();
  const enabled = getSetting("voice_boost") ?? true;

  return (
    <ToggleSwitch
      checked={enabled}
      onChange={(enabled) => updateSetting("voice_boost", enabled)}
      isUpdating={isUpdating("voice_boost")}
      label={t("settings.advanced.voiceBoost.title")}
      description={t("settings.advanced.voiceBoost.description")}
      descriptionMode={descriptionMode}
      grouped={grouped}
    />
  );
};
