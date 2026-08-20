/*
Embedded TinyJSON from https://github.com/pbhogan/TinyJSON (version 71fed96, 2019 May 10) directly here, with
custom namespace wrapped around it so it does not clash with any other embedded TinyJSON. Original license:

The MIT License (MIT)

Copyright (c) 2018 Alex Parker

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/

using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using System.Runtime.Serialization;
using System.Text;

namespace GaussianSplatting.Editor.Utils
{
    public static class JSONParser
    {
        #region ThreadStatic Fields
        [ThreadStatic]
        private static Stack<List<string>> splitArrayPool;

        [ThreadStatic]
        private static StringBuilder stringBuilder;

        [ThreadStatic]
        private static Dictionary<Type, Dictionary<string, FieldInfo>> fieldInfoCache;

        [ThreadStatic]
        private static Dictionary<Type, Dictionary<string, PropertyInfo>> propertyInfoCache;
        #endregion

        #region Public Methods
        public static T FromJson<T>(this string json)
        {
            InitializeThreadStaticVariables();

            string cleanedJson = RemoveWhitespaceFromJson(json);

            return (T)ParseValue(typeof(T), cleanedJson);
        }
        #endregion

        #region Private Methods
        private static void InitializeThreadStaticVariables()
        {
            if (propertyInfoCache == null)
                propertyInfoCache = new Dictionary<Type, Dictionary<string, PropertyInfo>>();
            if (fieldInfoCache == null)
                fieldInfoCache = new Dictionary<Type, Dictionary<string, FieldInfo>>();
            if (stringBuilder == null)
                stringBuilder = new StringBuilder();
            if (splitArrayPool == null)
                splitArrayPool = new Stack<List<string>>();
        }

        private static string RemoveWhitespaceFromJson(string json)
        {
            stringBuilder.Length = 0;
            for (int i = 0; i < json.Length; i++)
            {
                char c = json[i];
                if (c == '"')
                {
                    i = AppendUntilStringEnd(true, i, json);
                    continue;
                }
                if (char.IsWhiteSpace(c))
                    continue;

                stringBuilder.Append(c);
            }
            return stringBuilder.ToString();
        }

        private static int AppendUntilStringEnd(
            bool appendEscapeCharacter,
            int startIdx,
            string json
        )
        {
            stringBuilder.Append(json[startIdx]);
            for (int i = startIdx + 1; i < json.Length; i++)
            {
                if (json[i] == '\\')
                {
                    if (appendEscapeCharacter)
                        stringBuilder.Append(json[i]);
                    stringBuilder.Append(json[i + 1]);
                    i++;
                }
                else if (json[i] == '"')
                {
                    stringBuilder.Append(json[i]);
                    return i;
                }
                else
                    stringBuilder.Append(json[i]);
            }
            return json.Length - 1;
        }

        private static List<string> Split(string json)
        {
            List<string> splitArray =
                splitArrayPool.Count > 0 ? splitArrayPool.Pop() : new List<string>();
            splitArray.Clear();

            if (json.Length == 2)
                return splitArray;

            int parseDepth = 0;
            stringBuilder.Length = 0;

            for (int i = 1; i < json.Length - 1; i++)
            {
                switch (json[i])
                {
                    case '[':
                    case '{':
                        parseDepth++;
                        break;
                    case ']':
                    case '}':
                        parseDepth--;
                        break;
                    case '"':
                        i = AppendUntilStringEnd(true, i, json);
                        continue;
                    case ',':
                    case ':':
                        if (parseDepth == 0)
                        {
                            splitArray.Add(stringBuilder.ToString());
                            stringBuilder.Length = 0;
                            continue;
                        }
                        break;
                }

                stringBuilder.Append(json[i]);
            }

            splitArray.Add(stringBuilder.ToString());
            return splitArray;
        }

        #region Value Parsing Methods
        internal static object ParseValue(Type type, string json)
        {
            if (type == typeof(string))
                return ParseStringValue(json);

            if (type.IsPrimitive)
                return Convert.ChangeType(
                    json,
                    type,
                    System.Globalization.CultureInfo.InvariantCulture
                );

            if (type == typeof(decimal))
                return ParseDecimalValue(json);

            if (type == typeof(DateTime))
                return ParseDateTimeValue(json);

            if (json == "null")
                return null;

            if (type.IsEnum)
                return ParseEnumValue(type, json);

            if (type.IsArray)
                return ParseArrayValue(type, json);

            if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(List<>))
                return ParseListValue(type, json);

            if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(Dictionary<,>))
                return ParseDictionaryValue(type, json);

            if (type == typeof(object))
                return ParseAnonymousValue(json);

            if (json[0] == '{' && json[json.Length - 1] == '}')
                return ParseObject(type, json);

            return null;
        }

        private static string ParseStringValue(string json)
        {
            if (json.Length <= 2)
                return string.Empty;

            StringBuilder parseStringBuilder = new StringBuilder(json.Length);
            for (int i = 1; i < json.Length - 1; ++i)
            {
                if (json[i] == '\\' && i + 1 < json.Length - 1)
                {
                    int j = "\"\\nrtbf/".IndexOf(json[i + 1]);
                    if (j >= 0)
                    {
                        parseStringBuilder.Append("\"\\\n\r\t\b\f/"[j]);
                        ++i;
                        continue;
                    }
                    if (json[i + 1] == 'u' && i + 5 < json.Length - 1)
                    {
                        UInt32 c = 0;
                        if (
                            UInt32.TryParse(
                                json.Substring(i + 2, 4),
                                System.Globalization.NumberStyles.AllowHexSpecifier,
                                null,
                                out c
                            )
                        )
                        {
                            parseStringBuilder.Append((char)c);
                            i += 5;
                            continue;
                        }
                    }
                }
                parseStringBuilder.Append(json[i]);
            }
            return parseStringBuilder.ToString();
        }

        private static decimal ParseDecimalValue(string json)
        {
            decimal result;
            decimal.TryParse(
                json,
                System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture,
                out result
            );
            return result;
        }

        private static DateTime ParseDateTimeValue(string json)
        {
            DateTime result;
            DateTime.TryParse(
                json.Replace("\"", ""),
                System.Globalization.CultureInfo.InvariantCulture,
                System.Globalization.DateTimeStyles.None,
                out result
            );
            return result;
        }

        private static object ParseEnumValue(Type type, string json)
        {
            if (json[0] == '"')
                json = json.Substring(1, json.Length - 2);
            try
            {
                return Enum.Parse(type, json, false);
            }
            catch
            {
                return 0;
            }
        }

        private static object ParseArrayValue(Type type, string json)
        {
            Type arrayType = type.GetElementType();
            if (json[0] != '[' || json[json.Length - 1] != ']')
                return null;

            List<string> elems = Split(json);
            Array newArray = Array.CreateInstance(arrayType, elems.Count);
            for (int i = 0; i < elems.Count; i++)
                newArray.SetValue(ParseValue(arrayType, elems[i]), i);
            splitArrayPool.Push(elems);
            return newArray;
        }

        private static object ParseListValue(Type type, string json)
        {
            Type listType = type.GetGenericArguments()[0];
            if (json[0] != '[' || json[json.Length - 1] != ']')
                return null;

            List<string> elems = Split(json);
            var list = (IList)
                type.GetConstructor(new Type[] { typeof(int) })
                    .Invoke(new object[] { elems.Count });
            for (int i = 0; i < elems.Count; i++)
                list.Add(ParseValue(listType, elems[i]));
            splitArrayPool.Push(elems);
            return list;
        }

        private static object ParseDictionaryValue(Type type, string json)
        {
            Type[] args = type.GetGenericArguments();
            Type keyType = args[0];
            Type valueType = args[1];

            if (keyType != typeof(string))
                return null;

            if (json[0] != '{' || json[json.Length - 1] != '}')
                return null;

            List<string> elems = Split(json);
            if (elems.Count % 2 != 0)
                return null;

            var dictionary = (IDictionary)
                type.GetConstructor(new Type[] { typeof(int) })
                    .Invoke(new object[] { elems.Count / 2 });
            for (int i = 0; i < elems.Count; i += 2)
            {
                if (elems[i].Length <= 2)
                    continue;
                string keyValue = elems[i].Substring(1, elems[i].Length - 2);
                object val = ParseValue(valueType, elems[i + 1]);
                dictionary[keyValue] = val;
            }
            return dictionary;
        }
        #endregion

        #region Anonymous Value Parsing
        private static object ParseAnonymousValue(string json)
        {
            if (json.Length == 0)
                return null;

            if (json[0] == '{' && json[json.Length - 1] == '}')
            {
                List<string> elems = Split(json);
                if (elems.Count % 2 != 0)
                    return null;
                var dict = new Dictionary<string, object>(elems.Count / 2);
                for (int i = 0; i < elems.Count; i += 2)
                    dict[elems[i].Substring(1, elems[i].Length - 2)] = ParseAnonymousValue(
                        elems[i + 1]
                    );
                return dict;
            }

            if (json[0] == '[' && json[json.Length - 1] == ']')
            {
                List<string> items = Split(json);
                var finalList = new List<object>(items.Count);
                for (int i = 0; i < items.Count; i++)
                    finalList.Add(ParseAnonymousValue(items[i]));
                return finalList;
            }

            if (json[0] == '"' && json[json.Length - 1] == '"')
            {
                string str = json.Substring(1, json.Length - 2);
                return str.Replace("\\", string.Empty);
            }

            if (char.IsDigit(json[0]) || json[0] == '-')
            {
                if (json.Contains("."))
                {
                    double result;
                    double.TryParse(
                        json,
                        System.Globalization.NumberStyles.Float,
                        System.Globalization.CultureInfo.InvariantCulture,
                        out result
                    );
                    return result;
                }
                else
                {
                    int result;
                    int.TryParse(json, out result);
                    return result;
                }
            }

            if (json == "true")
                return true;
            if (json == "false")
                return false;

            return null;
        }
        #endregion

        #region Object Parsing Methods
        private static Dictionary<string, T> CreateMemberNameDictionary<T>(T[] members)
            where T : MemberInfo
        {
            Dictionary<string, T> nameToMember = new Dictionary<string, T>(
                StringComparer.OrdinalIgnoreCase
            );
            for (int i = 0; i < members.Length; i++)
            {
                T member = members[i];
                if (member.IsDefined(typeof(IgnoreDataMemberAttribute), true))
                    continue;

                string name = member.Name;
                if (member.IsDefined(typeof(DataMemberAttribute), true))
                {
                    DataMemberAttribute dataMemberAttribute = (DataMemberAttribute)
                        Attribute.GetCustomAttribute(member, typeof(DataMemberAttribute), true);
                    if (!string.IsNullOrEmpty(dataMemberAttribute.Name))
                        name = dataMemberAttribute.Name;
                }

                nameToMember.Add(name, member);
            }

            return nameToMember;
        }

        private static object ParseObject(Type type, string json)
        {
            object instance = FormatterServices.GetUninitializedObject(type);

            List<string> elems = Split(json);
            if (elems.Count % 2 != 0)
                return instance;

            Dictionary<string, FieldInfo> nameToField;
            if (!fieldInfoCache.TryGetValue(type, out nameToField))
            {
                nameToField = CreateMemberNameDictionary(
                    type.GetFields(
                        BindingFlags.Instance | BindingFlags.Public | BindingFlags.FlattenHierarchy
                    )
                );
                fieldInfoCache.Add(type, nameToField);
            }

            Dictionary<string, PropertyInfo> nameToProperty;
            if (!propertyInfoCache.TryGetValue(type, out nameToProperty))
            {
                nameToProperty = CreateMemberNameDictionary(
                    type.GetProperties(
                        BindingFlags.Instance | BindingFlags.Public | BindingFlags.FlattenHierarchy
                    )
                );
                propertyInfoCache.Add(type, nameToProperty);
            }

            for (int i = 0; i < elems.Count; i += 2)
            {
                if (elems[i].Length <= 2)
                    continue;
                string key = elems[i].Substring(1, elems[i].Length - 2);
                string value = elems[i + 1];

                FieldInfo fieldInfo;
                PropertyInfo propertyInfo;
                if (nameToField.TryGetValue(key, out fieldInfo))
                    fieldInfo.SetValue(instance, ParseValue(fieldInfo.FieldType, value));
                else if (nameToProperty.TryGetValue(key, out propertyInfo))
                    propertyInfo.SetValue(
                        instance,
                        ParseValue(propertyInfo.PropertyType, value),
                        null
                    );
            }

            return instance;
        }
        #endregion
        #endregion
    }
}
