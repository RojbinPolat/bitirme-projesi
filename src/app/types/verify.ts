export type VerifyRequest = {
  /**
   * Base64 (data URL olmadan) veya doğrudan data URL kabul edilebilir.
   * Backend'inize göre normalize edebilirsiniz.
   */
  probeImageBase64: string;
  claimedId?: string;
};

export type VerifyResponse =
  | {
      ok: true;
      similarity: number;
      decision: "match" | "no_match";
      message?: string;
    }
  | {
      ok: false;
      error: string;
      message?: string;
    };

