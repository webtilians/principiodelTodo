# IAM-01 seed commitments

Created after protocol commit f088b29, before implementation. No worlds generated.
Domain: INFINITO/IAM-01/v1. Custody: Windows DPAPI CurrentUser, outside Git.
Commitment = SHA256(UTF8(domain + / + split + / + index + /) || random_32_bytes).
DEV, CONFIRM and reserve remain unmaterialized. This is custody, not an independent blind custodian.

| Split | Index | SHA-256 |
|---|---:|---|
| dev | 0 | 0ced16e5429082de3487e99014ac935546d258624e940fb71287215d10f45c5c |
| dev | 1 | 09906a13bd5dd6d305c798ea0ac037d3f8bcd9095b0c0c3fad3f196adfa8e67d |
| dev | 2 | 2d23711148276cc618ce5a2ae086abc96dc34a083a5f396515d8581b1620982d |
| dev | 3 | d40c542fd5d17cc37b63ab425ce1c8a852c3c555cbb78beeb4ea36daa3632d1b |
| confirm | 0 | 8120a1b484a14b44f99424f728676a108e1cf2808798e15b0d0e5245612fb852 |
| confirm | 1 | bd745a9bb068427980d401510e3fb751d4ec118f1b94dfbf9a74503ad3565a20 |
| confirm | 2 | 9ac8b838234b00561bc5306d17c4dfb90639717ae4b0f6e3698fffaad82c72bd |
| confirm | 3 | 61992eeda4d8c7f798baaa9ee3a63b8776d254f55b992e6e14822e493ef1fac4 |
| confirm | 4 | 84731dcab062615b43c952cb28ceea7e9cac1ddac20b2fdb397c5563ffed62d1 |
| confirm | 5 | dbae15bf6a9e87dd0f369a1f68b8507dae793090e997867f672475097cf18fd8 |
| confirm | 6 | e6ad9eb0b3b02b0dea628fa9811287a2512c7b2e9a819f1e6b1701c07638ae11 |
| confirm | 7 | e3d946f4cbd520b30bc0b637f8b58a7bd8d89fda34675d67c81cadfd2aa30568 |
| confirm | 8 | ed7cb12be4a36cdf42c624988b3581a528448619420d04d00a02813acd51e20e |
| confirm | 9 | 7b39fafbd46579eb4a4befe5c81f144819fcbd38198df5fad51e32b91167b61e |
| confirm | 10 | 0a4f51c19cae03c4bb5fccae842244bdf468e206828b572064c6bca145118b47 |
| confirm | 11 | cd27f8898b146e8fa41a81f5a761e41d6b8931f57790b6f1a0a3d3c988909fd7 |
| confirm | 12 | 1561f33209f3858e5900fe28bbc6ed3e778fec200adbf0b8f43eaea0edf4f36e |
| confirm | 13 | 1cc2f3c20020d9498f354f704627e7d8151ebde93b3ddb15fe356c62f75475e6 |
| confirm | 14 | a94de4f6343570f030978b15304be789043d477d2f56d5810f4424c9096c8fb2 |
| confirm | 15 | 3f08d8455d95ceb8895f6e2e0e904405fce82b712de11b1a4db43acf26babe41 |
| confirm | 16 | dee1cfdf204fadec0e96c809037d0623d9af0ae6e43aea348561c052ce54db1d |
| confirm | 17 | 028a266a2da0acc711a254931ab8919803c1fec4138d2fbe8fe0b2aa40c3f112 |
| confirm | 18 | 6544386d62516a450946a9baae1a050818361da7b3a1d94935f8651ab748f5cb |
| confirm | 19 | ed289cc8d36b602fc0aa55379e7a9e58c3f8653defff679a21ba25bca7e69c06 |
| confirm | 20 | bcd8b50b9dd3c13f175dddf10acfab1b879c26c6360ab3e37f4c264767d3bf2c |
| confirm | 21 | d7a0829b7cd4b027d29c36aecfc9c9b0240a5acb8db2d05524ae0946d044df1a |
| confirm | 22 | c47f3d83dd9ea3e27abb10c18ac1acd2d6bf8f2cae240f44c48ba4df7d5e6e19 |
| confirm | 23 | 8f0fe8726ae1d7dbac90914cf96b28c7894c013f0d1ee6fbc53fc63acb0893e0 |
| confirm | 24 | 9fec25a008d5c3f2dd46286b5223d67ca5a7ac4449c3f9cb659cd157550ea1e4 |
| confirm | 25 | e429255d98f158489e4bf94fe28f22de5b4ca2f5a99f6f095df0157a36367467 |
| confirm | 26 | b76cb0eb2c2a0ce40bfa43b125233f1f1373083e6556f733ebd790a80ffb3e21 |
| confirm | 27 | f4b1688bf5d6dad0dfe72c3aad0ef7a6c80331e1dea8c3d52a1c24bb266ca386 |
| confirm | 28 | eac9d7ba022a89e3fc5e31a2db05ce6737494d2571ed639c7664dc9039e503ce |
| confirm | 29 | b4c115441e81f7fe69fb5df59e32c54aca1feb830f13fa64c8d80e554387389f |
| confirm | 30 | e2f9a7dab8c386278ac4ffd2dfe496113e930e508bb5c39e1dfe0304a633d3f1 |
| confirm | 31 | 87c1e9adb90f912c1cef91a1d95adaf2ec4099e0d80fe225663fdbb48bb8e76f |
| reserve | 0 | 45f897fa8bfe182f46034a0d01697c6491ac98638e8d97c167947841497d6bf7 |
| reserve | 1 | f41313654ce61b68a2c0bfeba5900d7f6f6fe39770e0c55d6048e0f5b2930c6a |
| reserve | 2 | 17560a680014099b3516d2ab7d2ea0431b408da2dfd5ffe07e25ecefa3691f6f |
| reserve | 3 | 17c3ae7ae3e44a6733e5ff3c81a7ee23de6606ff192724269b909e9083d8a436 |
