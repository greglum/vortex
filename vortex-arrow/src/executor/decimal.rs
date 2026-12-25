// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decimal export with the precision and scale of the requested Arrow type.
//!
//! Exporting a `Widen` child directly avoids an intermediate widening copy.

use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::Decimal32Array as ArrowDecimal32Array;
use arrow_array::Decimal64Array as ArrowDecimal64Array;
use arrow_array::Decimal128Array as ArrowDecimal128Array;
use arrow_array::Decimal256Array as ArrowDecimal256Array;
use arrow_buffer::i256;
use arrow_schema::DataType;
use num_traits::AsPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::Widen;
use vortex_array::arrays::widen::WidenArraySlotsExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::DecimalType;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;

use crate::null_buffer::to_null_buffer;

pub(super) fn to_arrow_decimal(
    array: ArrayRef,
    data_type: &DataType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    vortex_ensure!(
        array.dtype().is_decimal(),
        "Cannot convert Vortex array with dtype {} to an Arrow {} array",
        array.dtype(),
        data_type
    );
    let (DataType::Decimal32(precision, scale)
    | DataType::Decimal64(precision, scale)
    | DataType::Decimal128(precision, scale)
    | DataType::Decimal256(precision, scale)) = data_type
    else {
        unreachable!("to_arrow_decimal called with non-decimal type");
    };
    let decimal_dtype = DecimalDType::try_new(*precision, *scale)?;
    let array = array.cast(DType::Decimal(decimal_dtype, array.dtype().nullability()))?;

    // A `Widen` holds the same values in a narrower child. Exporting the child copies each value
    // once, into the Arrow width. Executing the `Widen` first would also copy each value into the
    // canonical width of `decimal_dtype`.
    let array = array.execute_until::<Widen>(ctx)?;
    let values = match array.as_opt::<Widen>() {
        Some(widen) => widen.values().clone(),
        None => array,
    };
    let values = values.execute::<DecimalArray>(ctx)?;

    match data_type {
        DataType::Decimal32(..) => to_arrow_decimal32(values, decimal_dtype, ctx),
        DataType::Decimal64(..) => to_arrow_decimal64(values, decimal_dtype, ctx),
        DataType::Decimal128(..) => to_arrow_decimal128(values, decimal_dtype, ctx),
        DataType::Decimal256(..) => to_arrow_decimal256(values, decimal_dtype, ctx),
        _ => unreachable!("to_arrow_decimal called with non-decimal type"),
    }
}

/// Exports `values` as an Arrow `Decimal32` with the precision and scale of `decimal_dtype`.
///
/// `values` can be the narrower child of a [`Widen`], whose own decimal dtype has a smaller
/// precision. The Arrow precision and scale therefore come from `decimal_dtype`, never from
/// `values`.
fn to_arrow_decimal32(
    values: DecimalArray,
    decimal_dtype: DecimalDType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let validity = values
        .as_ref()
        .validity()?
        .execute_mask(values.as_ref().len(), ctx)?;

    let buffer: Buffer<i32> = match values.values_type() {
        DecimalType::I8 => {
            Buffer::from_trusted_len_iter(values.buffer::<i8>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I16 => {
            Buffer::from_trusted_len_iter(values.buffer::<i16>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I32 => values.buffer::<i32>(),
        values_type @ (DecimalType::I64 | DecimalType::I128 | DecimalType::I256) => {
            vortex_bail!("Arrow Decimal32 cannot hold {decimal_dtype} values of type {values_type}")
        }
    };

    Ok(Arc::new(
        ArrowDecimal32Array::new(buffer.into_arrow_scalar_buffer(), to_null_buffer(validity))
            .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
    ))
}

/// Like [`to_arrow_decimal32`], but exports an Arrow `Decimal64`.
fn to_arrow_decimal64(
    values: DecimalArray,
    decimal_dtype: DecimalDType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let validity = values
        .as_ref()
        .validity()?
        .execute_mask(values.as_ref().len(), ctx)?;

    let buffer: Buffer<i64> = match values.values_type() {
        DecimalType::I8 => {
            Buffer::from_trusted_len_iter(values.buffer::<i8>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I16 => {
            Buffer::from_trusted_len_iter(values.buffer::<i16>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I32 => {
            Buffer::from_trusted_len_iter(values.buffer::<i32>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I64 => values.buffer::<i64>(),
        values_type @ (DecimalType::I128 | DecimalType::I256) => {
            vortex_bail!("Arrow Decimal64 cannot hold {decimal_dtype} values of type {values_type}")
        }
    };

    Ok(Arc::new(
        ArrowDecimal64Array::new(buffer.into_arrow_scalar_buffer(), to_null_buffer(validity))
            .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
    ))
}

/// Like [`to_arrow_decimal32`], but exports an Arrow `Decimal128`.
fn to_arrow_decimal128(
    values: DecimalArray,
    decimal_dtype: DecimalDType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let validity = values
        .as_ref()
        .validity()?
        .execute_mask(values.as_ref().len(), ctx)?;

    let buffer: Buffer<i128> = match values.values_type() {
        DecimalType::I8 => {
            Buffer::from_trusted_len_iter(values.buffer::<i8>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I16 => {
            Buffer::from_trusted_len_iter(values.buffer::<i16>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I32 => {
            Buffer::from_trusted_len_iter(values.buffer::<i32>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I64 => {
            Buffer::from_trusted_len_iter(values.buffer::<i64>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I128 => values.buffer::<i128>(),
        values_type @ DecimalType::I256 => {
            vortex_bail!(
                "Arrow Decimal128 cannot hold {decimal_dtype} values of type {values_type}"
            )
        }
    };

    Ok(Arc::new(
        ArrowDecimal128Array::new(buffer.into_arrow_scalar_buffer(), to_null_buffer(validity))
            .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
    ))
}

/// Like [`to_arrow_decimal32`], but exports an Arrow `Decimal256`.
fn to_arrow_decimal256(
    values: DecimalArray,
    decimal_dtype: DecimalDType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let validity = values
        .as_ref()
        .validity()?
        .execute_mask(values.as_ref().len(), ctx)?;

    let buffer: Buffer<i256> = match values.values_type() {
        DecimalType::I8 => {
            Buffer::from_trusted_len_iter(values.buffer::<i8>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I16 => {
            Buffer::from_trusted_len_iter(values.buffer::<i16>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I32 => {
            Buffer::from_trusted_len_iter(values.buffer::<i32>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I64 => {
            Buffer::from_trusted_len_iter(values.buffer::<i64>().into_iter().map(|x| x.as_()))
        }
        DecimalType::I128 => Buffer::from_trusted_len_iter(
            values
                .buffer::<i128>()
                .into_iter()
                .map(|x| vortex_array::dtype::i256::from_i128(x).into()),
        ),
        DecimalType::I256 => {
            Buffer::<i256>::from_byte_buffer(values.buffer_handle().clone().into_host_sync())
        }
    };

    Ok(Arc::new(
        ArrowDecimal256Array::new(buffer.into_arrow_scalar_buffer(), to_null_buffer(validity))
            .with_precision_and_scale(decimal_dtype.precision(), decimal_dtype.scale())?,
    ))
}

#[cfg(test)]
mod tests {
    //! Decimal export equivalence and width checks for canonical arrays and `Widen` children.

    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::Array;
    use arrow_array::Decimal128Array;
    use arrow_array::Decimal256Array;
    use arrow_array::StructArray as ArrowStructArray;
    use arrow_buffer::i256;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::WidenArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::DecimalType;
    use vortex_array::dtype::NativeDecimalType;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ExecuteArrowExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Checks the concrete Arrow array type and compares its dtype, values, and nulls.
    #[track_caller]
    fn assert_arrow_eq<T: Array + 'static>(actual: &arrow_array::ArrayRef, expected: T) {
        assert!(actual.as_any().is::<T>());
        let expected: arrow_array::ArrayRef = Arc::new(expected);
        assert_eq!(actual, &expected);
    }

    /// Presents `values` as a `Widen` with the logical `precision`, and the scale and nullability
    /// of `values`.
    fn widen(values: DecimalArray, precision: u8) -> VortexResult<ArrayRef> {
        let decimal_dtype = DecimalDType::new(precision, values.decimal_dtype().scale());
        let dtype = DType::Decimal(decimal_dtype, values.dtype().nullability());

        Ok(WidenArray::try_new(values.into_array(), dtype)?.into_array())
    }

    /// A child at the largest precision that `T` holds, with the smallest and largest values of
    /// that precision in its valid rows.
    ///
    /// A nullable child holds `garbage` in its null rows. Arrow equality ignores null rows, so the
    /// export must match the canonical export whatever the null rows hold.
    fn widen_child<T: NativeDecimalType>(garbage: T, nullable: bool) -> DecimalArray {
        let decimal_dtype = DecimalDType::new(T::MAX_PRECISION, 1);
        let min = T::MIN_BY_PRECISION[usize::from(T::MAX_PRECISION)];
        let max = T::MAX_BY_PRECISION[usize::from(T::MAX_PRECISION)];

        if nullable {
            DecimalArray::new(
                Buffer::from_iter([min, garbage, max, min, garbage]),
                decimal_dtype,
                Validity::from_iter([true, false, true, true, false]),
                &mut SESSION.create_execution_ctx(),
            )
        } else {
            DecimalArray::new(
                Buffer::from_iter([min, max, max, min, max]),
                decimal_dtype,
                Validity::NonNullable,
                &mut SESSION.create_execution_ctx(),
            )
        }
    }

    #[test]
    fn decimal_to_arrow() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let decimal_vortex = DecimalArray::new(
            buffer![1i128, 2i128, 3i128, 4i128, 5i128],
            DecimalDType::new(19, 2),
            Validity::NonNullable,
            &mut ctx,
        );
        let arrow = decimal_vortex.into_array().execute_arrow(
            Some(&Field::new("", DataType::Decimal128(19, 2), false)),
            &mut ctx,
        )?;
        assert_arrow_eq(
            &arrow,
            Decimal128Array::from(vec![1, 2, 3, 4, 5]).with_precision_and_scale(19, 2)?,
        );

        Ok(())
    }

    #[rstest]
    #[case::precision(DataType::Decimal128(21, 2))]
    #[case::larger_scale(DataType::Decimal128(21, 3))]
    #[case::smaller_scale(DataType::Decimal128(19, 1))]
    #[case::narrower_width(DataType::Decimal64(18, 2))]
    fn test_to_arrow_casts_to_requested_decimal(#[case] data_type: DataType) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let decimal = DecimalArray::new(
            buffer![120i128, -450, i128::MAX],
            DecimalDType::new(19, 2),
            Validity::from_iter([true, true, false]),
            &mut ctx,
        );
        let reference = Decimal128Array::from(vec![Some(120), Some(-450), None])
            .with_precision_and_scale(19, 2)?;

        let field = Field::new("", data_type, true);
        let actual = decimal.into_array().execute_arrow(Some(&field), &mut ctx)?;
        let expected = arrow_cast::cast(&reference, field.data_type())?;
        assert_eq!(&actual, &expected);

        Ok(())
    }

    #[rstest]
    #[case::decimal32(DataType::Decimal32, 9)]
    #[case::decimal64(DataType::Decimal64, 18)]
    #[case::decimal128(DataType::Decimal128, 38)]
    #[case::decimal256(DataType::Decimal256, 76)]
    fn test_to_arrow_decimal(
        #[case] arrow_type: fn(u8, i8) -> DataType,
        #[case] max_precision: u8,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = [-12, 0, 11];
        let reference = Decimal256Array::from_iter_values(values.map(i256::from_i128))
            .with_precision_and_scale(76, 1)?;

        for (precision, values_type) in [
            (2, DecimalType::I8),
            (4, DecimalType::I16),
            (9, DecimalType::I32),
            (18, DecimalType::I64),
            (38, DecimalType::I128),
            (76, DecimalType::I256),
        ] {
            if precision > max_precision {
                break;
            }

            let decimal = DecimalArray::from_iter(values, DecimalDType::new(precision, 1));
            assert_eq!(decimal.values_type(), values_type);

            let field = Field::new("", arrow_type(precision, 1), false);
            let actual = decimal.execute_arrow(Some(&field), &mut ctx)?;
            let expected = arrow_cast::cast(&reference, field.data_type())?;
            assert_eq!(&actual, &expected, "exporting {values_type} to {field}");
        }

        Ok(())
    }

    #[rstest]
    #[case::i8_p4_decimal32(i8::MAX, 4, DataType::Decimal32(4, 1))]
    #[case::i8_p4_decimal64(i8::MAX, 4, DataType::Decimal64(4, 1))]
    #[case::i8_p4_decimal128(i8::MAX, 4, DataType::Decimal128(4, 1))]
    #[case::i8_p4_decimal256(i8::MAX, 4, DataType::Decimal256(4, 1))]
    #[case::i32_p18_decimal64(i32::MAX, 18, DataType::Decimal64(18, 1))]
    #[case::i32_p18_decimal128(i32::MAX, 18, DataType::Decimal128(18, 1))]
    #[case::i32_p18_decimal256(i32::MAX, 18, DataType::Decimal256(18, 1))]
    #[case::i64_p38_decimal128(i64::MAX, 38, DataType::Decimal128(38, 1))]
    #[case::i64_p38_decimal256(i64::MAX, 38, DataType::Decimal256(38, 1))]
    #[case::i128_p76_decimal256(i128::MAX, 76, DataType::Decimal256(76, 1))]
    fn test_widen_to_arrow_matches_canonical<T: NativeDecimalType>(
        #[case] garbage: T,
        #[case] precision: u8,
        #[case] data_type: DataType,
        #[values(false, true)] nullable: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = widen(widen_child(garbage, nullable), precision)?;
        let canonical = array
            .clone()
            .execute::<DecimalArray>(&mut ctx)?
            .into_array();

        let field = Field::new("", data_type.clone(), nullable);
        let actual = array.execute_arrow(Some(&field), &mut ctx)?;
        let expected = canonical.execute_arrow(Some(&field), &mut ctx)?;
        assert_eq!(actual.data_type(), &data_type);
        assert_eq!(&actual, &expected);

        Ok(())
    }

    #[test]
    fn test_widen_to_arrow_uses_logical_precision() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = DecimalArray::new(
            buffer![-99i8, 0, 99],
            DecimalDType::new(2, 1),
            Validity::NonNullable,
            &mut ctx,
        );

        let arrow = widen(values, 4)?.execute_arrow(None, &mut ctx)?;
        assert_arrow_eq(
            &arrow,
            Decimal128Array::from(vec![-99, 0, 99]).with_precision_and_scale(4, 1)?,
        );

        Ok(())
    }

    #[test]
    fn test_sliced_widen_to_arrow() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = DecimalArray::new(
            buffer![10i32, i32::MAX, 30, 40, 50],
            DecimalDType::new(9, 2),
            Validity::from_iter([true, false, true, true, true]),
            &mut ctx,
        );

        let sliced = widen(values, 18)?.slice(1..4)?;
        let field = Field::new("", DataType::Decimal128(18, 2), true);
        let arrow = sliced.execute_arrow(Some(&field), &mut ctx)?;
        assert_arrow_eq(
            &arrow,
            Decimal128Array::from(vec![None, Some(30), Some(40)])
                .with_precision_and_scale(18, 2)?,
        );

        Ok(())
    }

    #[test]
    fn test_struct_with_widen_field_to_arrow() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = DecimalArray::new(
            buffer![1i32, 2, 3],
            DecimalDType::new(9, 2),
            Validity::NonNullable,
            &mut ctx,
        );
        let array = StructArray::from_fields(&[("price", widen(values, 18)?)])?.into_array();

        let arrow = array.execute_arrow(None, &mut ctx)?;
        let arrow = arrow
            .as_any()
            .downcast_ref::<ArrowStructArray>()
            .vortex_expect("the requested Arrow type fixes the concrete array type");
        assert_arrow_eq(
            arrow.column(0),
            Decimal128Array::from(vec![1, 2, 3]).with_precision_and_scale(18, 2)?,
        );

        Ok(())
    }

    #[rstest]
    #[case::precision(10i128.pow(18), DataType::Decimal64(18, 2), "does not fit in precision")]
    #[case::scale(121, DataType::Decimal128(19, 1), "would lose precision")]
    fn test_to_arrow_rejects_value_that_does_not_fit(
        #[case] value: i128,
        #[case] data_type: DataType,
        #[case] message: &str,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = DecimalArray::new(
            buffer![value, 0],
            DecimalDType::new(19, 2),
            Validity::from_iter([true, false]),
            &mut ctx,
        );

        let err = values
            .into_array()
            .execute_arrow(Some(&Field::new("", data_type, true)), &mut ctx)
            .expect_err("a valid value that the requested type cannot hold must fail");
        assert!(err.to_string().contains(message), "{err}");

        Ok(())
    }
}
